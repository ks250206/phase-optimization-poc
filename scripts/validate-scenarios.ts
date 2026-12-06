/**
 * Validates every scenario fixture: hull coverage / degeneracy, stable phases,
 * reference optimum on the default lattice and basin structure.
 * Run: pnpm run validate:scenarios
 */
import { formatComposition } from "../src/domain/composition";
import { createSearchDomain, connectedComponents } from "../src/domain/searchDomain";
import { basinSummary, computeReference } from "../src/benchmark/reference";
import { createTruthModel, scenarioVariant } from "../src/property/objective";
import { SCENARIOS, SCENARIO_IDS } from "../src/property/scenarios";

for (const id of SCENARIO_IDS) {
  const variant = scenarioVariant(SCENARIOS[id], Number(process.env.SCENARIO_SEED ?? 0));
  if (!variant.ok) throw new Error(`${id}: scenario seed rejected: ${variant.reason}`);
  const sc = variant.scenario;
  const model = createTruthModel(sc);
  const resolution = Number(process.env.N ?? sc.defaultResolution);
  const domain = createSearchDomain({
    ...sc.domain,
    resolution,
    temperature: sc.thermal?.temperature ?? null,
  });
  const ref = computeReference(domain, model);
  console.log(
    `\n== ${sc.name}  (domain ${sc.domain.kind}, N=${resolution}, |D|=${domain.size}, components=${connectedComponents(domain)})`,
  );
  if (model.hull) {
    const h = model.hull;
    console.log(
      `  hull: ${h.facets.length} facets, coverage=${h.coverage.toFixed(12)}, degenerate=${h.degenerate}`,
    );
    console.log(`  stable: ${h.stable.map((i) => h.phases[i]!.id).join(", ")}`);
    const meta = h.phases
      .filter((_, i) => h.eHull[i]! > 0)
      .map((p) => `${p.id}(+${h.eHull[h.phases.indexOf(p)]!.toFixed(3)})`);
    console.log(`  metastable: ${meta.join(", ") || "none"}`);
  }
  console.log(
    `  f* = ${ref.best.toFixed(4)} at ${ref.argmax.length} point(s): ${formatComposition(domain.compositionAt(ref.argmax[0]!), 2)}  (${ref.elapsedMs.toFixed(0)} ms)`,
  );
  const regions = basinSummary(domain, ref.field, ref.best - 0.6);
  for (const r of regions.slice(0, 3)) {
    const local = basinSummary(domain, ref.field, r.peak - 0.3).find(
      (q) => q.peakIndex === r.peakIndex,
    );
    console.log(
      `  basin(peak-0.3) at ${formatComposition(domain.compositionAt(r.peakIndex), 2)}: ${local?.size ?? "merged"} points`,
    );
  }
  const peaks = localMaxima(domain, ref.field).slice(0, 5);
  console.log(
    `  top local maxima: ${peaks.map((i) => `${ref.field[i]!.toFixed(3)}@${formatComposition(domain.compositionAt(i), 2)}`).join(" | ")}`,
  );
  console.log(
    `  regions within 0.6 of f*: ${regions
      .slice(0, 5)
      .map(
        (r) =>
          `[peak ${r.peak.toFixed(3)} size ${r.size} @ ${formatComposition(domain.compositionAt(r.peakIndex), 2)}]`,
      )
      .join(" ")}`,
  );
  const within01 = Array.from(ref.field).filter((v) => v >= ref.best - 0.1).length;
  console.log(
    `  points with regret <= 0.1: ${within01} (${((within01 / domain.size) * 100).toFixed(3)}%)`,
  );
}

function localMaxima(domain: ReturnType<typeof createSearchDomain>, field: Float64Array): number[] {
  const out: number[] = [];
  for (let i = 0; i < domain.size; i++) {
    const nb = domain.neighbors(domain.pointAt(i));
    if (nb.every((p) => field[domain.indexOf(p)]! <= field[i]!)) out.push(i);
  }
  return out.sort((a, b) => field[b]! - field[a]!);
}
