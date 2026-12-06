/** Headless multi-seed benchmark. Usage: SCENARIO=S1 BUDGET=256 SEEDS=10 pnpm exec vpx scripts/bench.ts */
import { createSearchDomain } from "../src/domain/searchDomain";
import { computeReference } from "../src/benchmark/reference";
import { runToCompletion, type RunResult } from "../src/benchmark/runner";
import { summarize } from "../src/benchmark/summary";
import { createTruthModel } from "../src/property/objective";
import { SCENARIOS, type ScenarioId } from "../src/property/scenarios";
import { OPTIMIZERS } from "../src/optimizers/registry";

const id = (process.env.SCENARIO ?? "S1") as ScenarioId;
const budget = Number(process.env.BUDGET ?? 256);
const seeds = Number(process.env.SEEDS ?? 10);
const only = process.env.ALGOS?.split(",");
const sc = SCENARIOS[id];
const model = createTruthModel(sc);
const domain = createSearchDomain({
  ...sc.domain,
  resolution: Number(process.env.N ?? sc.defaultResolution),
});
const ref = computeReference(domain, model);
const groups = new Map<string, RunResult[]>();
for (const f of OPTIMIZERS) {
  if (only && !only.includes(f.id)) continue;
  const runs: RunResult[] = [];
  const t0 = performance.now();
  for (let s = 0; s < seeds; s++) {
    runs.push(
      runToCompletion(
        {
          scenarioId: id,
          scenarioSeed: 0,
          domain: domain.spec,
          optimizerId: f.id,
          params: process.env.PARAMS ? JSON.parse(process.env.PARAMS) : {},
          budget,
          initialCount: 16,
          runSeed: Number(process.env.SEED_OFFSET ?? 1000) + s,
        },
        domain,
        model,
      ),
    );
  }
  groups.set(f.id, runs);
  console.log(`${f.id.padEnd(7)} ${((performance.now() - t0) / seeds).toFixed(0)} ms/run`);
}
for (const s of summarize(groups, { checkpoint: budget, epsilon: 0.1, fStar: ref.best })) {
  console.log(
    `${s.optimizerId.padEnd(7)} median regret ${s.medianRegret.toFixed(3)} [${s.q1.toFixed(3)}, ${s.q3.toFixed(3)}] success ${(s.successRate * 100).toFixed(0)}% auc ${s.medianAuc.toFixed(3)} uniq ${s.meanUnique.toFixed(0)} dup ${s.meanDuplicates.toFixed(0)} p_holm ${s.vsBest?.pHolm.toFixed(3) ?? "-"}`,
  );
}
