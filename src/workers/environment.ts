import { computeReference } from "../benchmark/reference";
import { createSearchDomain, type DomainSpec, type SearchDomain } from "../domain/searchDomain";
import { createTruthModel, scenarioVariant, type TruthModel } from "../property/objective";
import { SCENARIOS, type ScenarioId } from "../property/scenarios";

export interface Environment {
  readonly domain: SearchDomain;
  readonly model: TruthModel;
  /** Exact lattice optimum of this instance (computed once, on demand). */
  referenceBest(): number;
}

const cache = new Map<string, Environment>();

/** Build (and memoise) the domain + truth model for a scenario/domain pair. */
export function getEnvironment(
  scenarioId: ScenarioId,
  scenarioSeed: number,
  spec: DomainSpec,
): Environment {
  const key = JSON.stringify([scenarioId, scenarioSeed, spec]);
  const hit = cache.get(key);
  if (hit) return hit;
  const variant = scenarioVariant(SCENARIOS[scenarioId], scenarioSeed);
  if (!variant.ok) throw new Error(`Scenario seed ${scenarioSeed} rejected: ${variant.reason}`);
  const domain = createSearchDomain(spec);
  const model = createTruthModel(variant.scenario);
  let best: number | null = null;
  const env: Environment = {
    domain,
    model,
    referenceBest: () => (best ??= computeReference(domain, model).best),
  };
  if (cache.size > 16) cache.clear();
  cache.set(key, env);
  return env;
}
