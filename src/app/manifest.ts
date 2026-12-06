import type { RunResult } from "../benchmark/runner";
import { DEFAULT_TOLERANCES } from "../thermodynamics/hull";
import { getOptimizer } from "../optimizers/registry";
import { domainSpecOf, type BenchmarkConfig } from "./state";

export const MANIFEST_VERSION = 1;
export const APP_COMMIT: string = import.meta.env.VITE_APP_COMMIT ?? "dev";

export interface RunManifest {
  readonly version: number;
  readonly appCommit: string;
  readonly fixtureHash: string;
  readonly scenarioId: string;
  readonly scenarioSeed: number;
  readonly optimizers: readonly { id: string; version: string; params: unknown }[];
  readonly domain: ReturnType<typeof domainSpecOf>;
  readonly resolution: number;
  readonly budget: number;
  readonly initialDesign: { count: number; policy: string };
  readonly runSeeds: readonly number[];
  readonly noiseSeedPolicy: string;
  readonly tolerances: typeof DEFAULT_TOLERANCES;
  readonly workerCount: number;
  readonly environment: { userAgent: string; hardwareConcurrency: number | null; mode: string };
  readonly units: Record<string, string>;
  readonly timestamps: { started: string | null; finished: string | null; exported: string };
  readonly syntheticDataNotice: string;
}

export function buildManifest(
  config: BenchmarkConfig,
  fixtureHash: string,
  results: readonly RunResult[],
  startedAt: string | null,
  finishedAt: string | null,
): RunManifest {
  const seeds = [...new Set(results.map((r) => r.config.runSeed))].sort((a, b) => a - b);
  return {
    version: MANIFEST_VERSION,
    appCommit: APP_COMMIT,
    fixtureHash,
    scenarioId: config.scenarioId,
    scenarioSeed: config.scenarioSeed,
    optimizers: config.algorithms.map((id) => ({
      id,
      version: getOptimizer(id).version,
      params: { ...getOptimizer(id).defaults, ...(config.params[id] ?? {}) },
    })),
    domain: domainSpecOf(config),
    resolution: config.resolution,
    budget: config.budget,
    initialDesign: {
      count: config.initialCount,
      policy: "seeded uniform distinct feasible points, hash32(runSeed, 0x1417)",
    },
    runSeeds: seeds,
    noiseSeedPolicy:
      "observation = f + sd·N(0,1) from hash32(0x0b5e, scenarioSeed, N, pointKey, replicateIndex); independent of optimizer RNG",
    tolerances: DEFAULT_TOLERANCES,
    workerCount: config.workers,
    environment: {
      userAgent: typeof navigator !== "undefined" ? navigator.userAgent : "node",
      hardwareConcurrency:
        typeof navigator !== "undefined" ? (navigator.hardwareConcurrency ?? null) : null,
      mode: import.meta.env.MODE,
    },
    units: {
      objective: "log10(sigma / S cm^-1), synthetic",
      gibbs: "eV/atom, synthetic",
      composition: "atomic fraction [Li, P, Ge, S]",
      time: "ms",
    },
    timestamps: { started: startedAt, finished: finishedAt, exported: new Date().toISOString() },
    syntheticDataNotice:
      "All phases, energies, conductivities and optima are synthetic; they do not reproduce the real Li–P–Ge–S system.",
  };
}
