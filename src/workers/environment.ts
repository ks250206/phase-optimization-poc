import { createSearchDomain, type DomainSpec, type SearchDomain } from "../domain/searchDomain";
import { createTruthModel, scenarioVariant, type TruthModel } from "../property/objective";
import { SCENARIOS, type ScenarioId } from "../property/scenarios";

export interface Environment {
  readonly domain: SearchDomain;
  readonly model: TruthModel;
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
  const env = { domain: createSearchDomain(spec), model: createTruthModel(variant.scenario) };
  if (cache.size > 6) cache.clear();
  cache.set(key, env);
  return env;
}
