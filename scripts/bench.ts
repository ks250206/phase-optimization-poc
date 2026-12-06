/**
 * Headless multi-seed benchmark.
 * Usage: SCENARIO=S1 BUDGET=256 SEEDS=10 vpx scripts/bench.ts
 * Env: SEED_OFFSET (first run seed, default 1000 = development seeds),
 *      SCENARIO_SEED (default 0), INSTANCES=1 (new instance per run seed),
 *      ALGOS=sa,bo  PARAMS='{"t0":0.5}'  N=150
 */
import { createSearchDomain } from "../src/domain/searchDomain";
import { computeReference } from "../src/benchmark/reference";
import { runToCompletion, type RunResult } from "../src/benchmark/runner";
import { summarize } from "../src/benchmark/summary";
import { createTruthModel, instanceSeeds, scenarioVariant } from "../src/property/objective";
import { SCENARIOS, type ScenarioId } from "../src/property/scenarios";
import { OPTIMIZERS } from "../src/optimizers/registry";

const id = (process.env.SCENARIO ?? "S1") as ScenarioId;
const budget = Number(process.env.BUDGET ?? 256);
const seeds = Number(process.env.SEEDS ?? 10);
const seedOffset = Number(process.env.SEED_OFFSET ?? 1000);
const scenarioSeed = Number(process.env.SCENARIO_SEED ?? 0);
const perRun = process.env.INSTANCES === "1";
const only = process.env.ALGOS?.split(",");
const sc = SCENARIOS[id];
const domain = createSearchDomain({
  ...sc.domain,
  resolution: Number(process.env.N ?? sc.defaultResolution),
  temperature: sc.thermal?.temperature ?? null,
});

const instanceOf = perRun
  ? instanceSeeds(sc, scenarioSeed, seeds)
  : Array.from({ length: seeds }, () => scenarioSeed);
const envs = new Map<number, { model: ReturnType<typeof createTruthModel>; fStar: number }>();
function env(seed: number) {
  let e = envs.get(seed);
  if (!e) {
    const v = scenarioVariant(sc, seed);
    if (!v.ok) throw new Error(`scenario seed ${seed} rejected: ${v.reason}`);
    const model = createTruthModel(v.scenario);
    e = { model, fStar: computeReference(domain, model).best };
    envs.set(seed, e);
  }
  return e;
}

const groups = new Map<string, RunResult[]>();
for (const f of OPTIMIZERS) {
  if (only && !only.includes(f.id)) continue;
  const runs: RunResult[] = [];
  const t0 = performance.now();
  for (let s = 0; s < instanceOf.length; s++) {
    const e = env(instanceOf[s]!);
    const r = runToCompletion(
      {
        scenarioId: id,
        scenarioSeed: instanceOf[s]!,
        domain: domain.spec,
        optimizerId: f.id,
        params: process.env.PARAMS ? JSON.parse(process.env.PARAMS) : {},
        budget,
        initialCount: 16,
        runSeed: seedOffset + s,
      },
      domain,
      e.model,
    );
    runs.push({ ...r, fStar: e.fStar });
  }
  groups.set(f.id, runs);
  console.log(
    `${f.id.padEnd(7)} ${((performance.now() - t0) / instanceOf.length).toFixed(0)} ms/run`,
  );
}
if (perRun)
  console.log(`instances: ${new Set(instanceOf).size} (scenario seeds ${instanceOf.join(",")})`);
const fallback = env(instanceOf[0]!).fStar;
for (const s of summarize(groups, { checkpoint: budget, epsilon: 0.1, fStar: fallback })) {
  console.log(
    `${s.optimizerId.padEnd(7)} median regret ${s.medianRegret.toFixed(3)} [${s.q1.toFixed(3)}, ${s.q3.toFixed(3)}] success ${(s.successRate * 100).toFixed(0)}% auc ${s.medianAuc.toFixed(3)} uniq ${s.meanUnique.toFixed(0)} dup ${s.meanDuplicates.toFixed(0)} p_holm ${s.vsBest?.pHolm.toFixed(3) ?? "-"}`,
  );
}
