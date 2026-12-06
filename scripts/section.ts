/**
 * Print a phase-diagram section as text (regions as letters + legend).
 *
 * Pseudo-binary T–x:     SCENARIO=S7 vpx scripts/section.ts Li3PS4 Li4GeS4 [tMin tMax]
 * Pseudo-ternary at T:   SCENARIO=S7 vpx scripts/section.ts Li2S P2S5 GeS2 900
 * Env: SCENARIO (default S7), SCENARIO_SEED (default 0), NX / NT / N (grid size).
 * T–x sections also list their invariant reactions.
 */
import { createTruthModel, scenarioVariant } from "../src/property/objective";
import { SCENARIOS, type ScenarioId } from "../src/property/scenarios";
import {
  computeSection,
  findInvariants,
  parseEndMember,
  type SectionSpec,
} from "../src/thermodynamics/section";

const id = (process.env.SCENARIO ?? "S7") as ScenarioId;
const variant = scenarioVariant(SCENARIOS[id], Number(process.env.SCENARIO_SEED ?? 0));
if (!variant.ok) throw new Error(variant.reason);
const system = createTruthModel(variant.scenario).thermal;
if (!system) throw new Error(`${id} has no phase model`);

const args = process.argv.slice(2);
const formulas = args.filter((a) => !/^\d+(\.\d+)?$/.test(a));
const numbers = args.filter((a) => /^\d+(\.\d+)?$/.test(a)).map(Number);
const members = (formulas.length ? formulas : ["Li3PS4", "Li4GeS4"]).map(parseEndMember);

let spec: SectionSpec;
if (members.length === 2) {
  spec = {
    kind: "binary",
    members: [members[0]!, members[1]!],
    tMin: numbers[0] ?? 300,
    tMax: numbers[1] ?? 1500,
    nx: Number(process.env.NX ?? 61),
    nt: Number(process.env.NT ?? 25),
  };
} else if (members.length === 3) {
  spec = {
    kind: "ternary",
    members: [members[0]!, members[1]!, members[2]!],
    temperature: numbers[0] ?? 900,
    n: Number(process.env.N ?? 40),
  };
} else throw new Error("Give two (T–x) or three (isothermal) end-member formulas.");

const t0 = performance.now();
const g = computeSection(system, spec);
const ms = performance.now() - t0;
const sym = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const ch = (r: number) => (r < 0 ? " " : (sym[r] ?? "?"));
if (spec.kind === "binary") {
  for (let j = g.height - 1; j >= 0; j--) {
    const t = spec.tMin + ((spec.tMax - spec.tMin) * j) / (g.height - 1);
    let row = `${String(Math.round(t)).padStart(5)} K `;
    for (let i = 0; i < g.width; i++) row += ch(g.region[j * g.width + i]!);
    console.log(row);
  }
  console.log(`        ${members[0]!.label} … x … ${members[1]!.label}`);
} else {
  // Row j (top = C) is indented so the triangle reads naturally.
  for (let j = spec.n; j >= 0; j--) {
    let row = " ".repeat(j);
    for (let i = 0; i + j <= spec.n; i++) row += ch(g.region[j * g.width + i]!) + " ";
    console.log(row);
  }
  console.log(
    `A = ${members[0]!.label} (left), B = ${members[1]!.label} (right), C = ${members[2]!.label} (top), T = ${spec.temperature} K`,
  );
}
g.names.forEach((n, r) => console.log(`  ${ch(r)}  ${n}`));
console.log(
  `${g.total} equilibria in ${ms.toFixed(0)} ms (${id}, seed ${process.env.SCENARIO_SEED ?? 0})`,
);
if (spec.kind === "binary") {
  const t1 = performance.now();
  const inv = findInvariants(system, g);
  console.log(`invariant reactions (${(performance.now() - t1).toFixed(0)} ms):`);
  for (const r of inv)
    console.log(
      `  ${r.t.toFixed(1).padStart(7)} K  x ${(r.i0 / (g.width - 1)).toFixed(2)}–${(r.i1 / (g.width - 1)).toFixed(2)}  ${r.reaction}`,
    );
}
