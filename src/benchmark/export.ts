import {
  FLAG_DUPLICATE,
  FLAG_FAILED,
  FLAG_INITIAL,
  type RunConfig,
  type RunResult,
} from "./runner";
import type { AlgorithmSummary } from "./summary";
import { axisTemperature } from "../domain/searchDomain";

export const EXPORT_SCHEMA = "phase-optimization-poc/benchmark";
export const EXPORT_SCHEMA_VERSION = 1;

/** JSON-safe representation of a run (typed arrays → number arrays, NaN → null). */
export interface SerializedRun {
  readonly config: RunConfig;
  readonly optimizerVersion: string;
  readonly points: number[];
  /** Temperature level per evaluation (temperature-axis domains only). */
  readonly levels?: number[];
  readonly observed: (number | null)[];
  readonly truth: number[];
  readonly flags: number[];
  readonly bestTrue: number[];
  readonly recommendedTrue: (number | null)[];
  readonly uniquePoints: number;
  readonly duplicates: number;
  readonly failures: number;
  readonly invalidProposals: number;
  readonly repairs: RunResult["repairs"];
  readonly optimizerMs: number;
  readonly oracleMs: number;
  readonly elapsedMs: number;
  readonly diagnostics: Readonly<Record<string, number>>;
  readonly fStar?: number;
}

const nanToNull = (a: ArrayLike<number>) => Array.from(a, (v) => (Number.isNaN(v) ? null : v));
const nullToNan = (a: readonly (number | null)[]) =>
  Float64Array.from(a, (v) => (v === null ? NaN : v));

export function serializeRun(r: RunResult): SerializedRun {
  return {
    config: r.config,
    optimizerVersion: r.optimizerVersion,
    points: Array.from(r.points),
    ...(r.levels ? { levels: Array.from(r.levels) } : {}),
    observed: nanToNull(r.observed),
    truth: Array.from(r.truth),
    flags: Array.from(r.flags),
    bestTrue: Array.from(r.bestTrue),
    recommendedTrue: nanToNull(r.recommendedTrue),
    uniquePoints: r.uniquePoints,
    duplicates: r.duplicates,
    failures: r.failures,
    invalidProposals: r.invalidProposals,
    repairs: r.repairs,
    optimizerMs: r.optimizerMs,
    oracleMs: r.oracleMs,
    elapsedMs: r.elapsedMs,
    diagnostics: r.diagnostics,
    ...(r.fStar === undefined ? {} : { fStar: r.fStar }),
  };
}

export function deserializeRun({ levels, ...s }: SerializedRun): RunResult {
  return {
    ...s,
    points: Uint16Array.from(s.points),
    ...(levels ? { levels: Uint16Array.from(levels) } : {}),
    observed: nullToNan(s.observed),
    truth: Float64Array.from(s.truth),
    flags: Uint8Array.from(s.flags),
    bestTrue: Float64Array.from(s.bestTrue),
    recommendedTrue: nullToNan(s.recommendedTrue),
  };
}

export interface ExportDocument<M = unknown> {
  readonly schema: typeof EXPORT_SCHEMA;
  readonly schemaVersion: number;
  readonly manifest: M;
  readonly reference: {
    readonly best: number;
    readonly argmax: readonly (readonly number[])[];
    readonly domainSize: number;
  };
  readonly runs: readonly SerializedRun[];
}

export function buildExportDocument<M>(
  manifest: M,
  reference: ExportDocument["reference"],
  runs: readonly RunResult[],
): ExportDocument<M> {
  return {
    schema: EXPORT_SCHEMA,
    schemaVersion: EXPORT_SCHEMA_VERSION,
    manifest,
    reference,
    runs: runs.map(serializeRun),
  };
}

export function parseExportDocument(text: string): ExportDocument<{ fixtureHash?: string }> {
  const doc = JSON.parse(text) as ExportDocument<{ fixtureHash?: string }>;
  if (doc.schema !== EXPORT_SCHEMA)
    throw new Error("Not a phase-optimization-poc benchmark export.");
  if (doc.schemaVersion !== EXPORT_SCHEMA_VERSION) {
    throw new Error(
      `Unsupported schema version ${doc.schemaVersion} (expected ${EXPORT_SCHEMA_VERSION}).`,
    );
  }
  if (!Array.isArray(doc.runs)) throw new Error("Export has no runs.");
  return doc;
}

const csvCell = (v: unknown): string => {
  if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) return "";
  const s =
    typeof v === "string"
      ? v
      : typeof v === "number" || typeof v === "boolean"
        ? String(v)
        : JSON.stringify(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};
const csvRow = (cells: unknown[]) => cells.map(csvCell).join(",");

/** Per-evaluation CSV. truth/best_true/regret are offline columns (not optimizer-visible). */
export function runsToCsv(runs: readonly RunResult[], fStar: number): string {
  const lines = [
    csvRow([
      "optimizer",
      "run_seed",
      "scenario_seed",
      "eval_index",
      "k_Li",
      "k_P",
      "k_Ge",
      "k_S",
      "x_Li",
      "x_P",
      "x_Ge",
      "x_S",
      "temperature_K",
      "observed",
      "failed",
      "duplicate",
      "initial",
      "truth_offline",
      "best_true_offline",
      "regret_offline",
    ]),
  ];
  for (const r of runs) {
    const n = r.config.domain.resolution;
    const axis = r.config.domain.temperature;
    for (let i = 0; i < r.truth.length; i++) {
      const k = [
        r.points[4 * i]!,
        r.points[4 * i + 1]!,
        r.points[4 * i + 2]!,
        r.points[4 * i + 3]!,
      ];
      const f = r.flags[i]!;
      lines.push(
        csvRow([
          r.config.optimizerId,
          r.config.runSeed,
          r.config.scenarioSeed,
          i + 1,
          ...k,
          ...k.map((v) => (v / n).toFixed(6)),
          axis && r.levels ? axisTemperature(axis, r.levels[i]!) : "",
          r.observed[i],
          f & FLAG_FAILED ? 1 : 0,
          f & FLAG_DUPLICATE ? 1 : 0,
          f & FLAG_INITIAL ? 1 : 0,
          r.truth[i],
          r.bestTrue[i],
          Math.max(0, (r.fStar ?? fStar) - r.bestTrue[i]!),
        ]),
      );
    }
  }
  return lines.join("\n") + "\n";
}

export function summaryToCsv(summary: readonly AlgorithmSummary[], epsilon: number): string {
  const lines = [
    csvRow([
      "optimizer",
      "runs",
      "checkpoint",
      "median_regret",
      "q1",
      "q3",
      "ci95_low",
      "ci95_high",
      "median_recommended_regret",
      `success_rate_eps_${epsilon}`,
      "median_auc",
      "median_time_to_target",
      "reached",
      "mean_unique",
      "mean_duplicates",
      "mean_failures",
      "mean_optimizer_ms",
      "mean_oracle_ms",
      "vs_best_mean_diff",
      "vs_best_p",
      "vs_best_p_holm",
    ]),
  ];
  for (const s of summary) {
    lines.push(
      csvRow([
        s.optimizerId,
        s.runs,
        s.checkpoint,
        s.medianRegret,
        s.q1,
        s.q3,
        s.ci[0],
        s.ci[1],
        s.medianRecommendedRegret,
        s.successRate,
        s.medianAuc,
        Number.isFinite(s.medianTimeToTarget) ? s.medianTimeToTarget : "censored",
        s.reached,
        s.meanUnique,
        s.meanDuplicates,
        s.meanFailures,
        s.meanOptimizerMs,
        s.meanOracleMs,
        s.vsBest?.diff,
        s.vsBest?.p,
        s.vsBest?.pHolm,
      ]),
    );
  }
  return lines.join("\n") + "\n";
}
