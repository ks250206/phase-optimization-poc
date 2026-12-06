import type { RunConfig, RunResult } from "../benchmark/runner";
import type { Composition, GridPoint } from "../domain/composition";
import type { DomainKind, ElementBounds } from "../domain/searchDomain";
import { instanceSeeds } from "../property/objective";
import { SCENARIOS, type ScenarioId } from "../property/scenarios";
import { DEFAULT_SELECTION, OPTIMIZERS } from "../optimizers/registry";
import type { OptimizerId, OptimizerParams } from "../optimizers/types";
import type { ReferencePayload } from "../workers/messages";

export interface BenchmarkConfig {
  readonly scenarioId: ScenarioId;
  readonly scenarioSeed: number;
  readonly domainKind: DomainKind;
  readonly useBounds: boolean;
  readonly bounds: ElementBounds;
  readonly resolution: number;
  readonly algorithms: readonly OptimizerId[];
  readonly params: Readonly<Partial<Record<OptimizerId, OptimizerParams>>>;
  readonly budget: number;
  readonly seeds: number;
  /** First evaluation run seed (dev seeds 1000+ were used for tuning). */
  readonly seedOffset: number;
  readonly initialCount: number;
  readonly workers: number;
  readonly epsilon: number;
  /**
   * Use a different problem instance for every run seed (scenario seed =
   * the i-th accepted seed from `scenarioSeed`), shared by all algorithms of
   * that run seed so comparisons stay paired.
   */
  readonly instancePerRun: boolean;
}

export type ReferenceState =
  | { readonly status: "idle" }
  | { readonly status: "computing"; readonly progress: number }
  | { readonly status: "ready"; readonly data: ReferencePayload; readonly key: string }
  | { readonly status: "error"; readonly message: string };

export type BenchmarkStatus = "idle" | "running" | "paused" | "done" | "cancelled" | "error";

export interface BenchmarkState {
  readonly status: BenchmarkStatus;
  readonly generation: number;
  readonly total: number;
  readonly completed: number;
  readonly partial: number;
  readonly results: readonly RunResult[];
  /** Config snapshot of the benchmark the results belong to. */
  readonly config: BenchmarkConfig | null;
  readonly referenceKey: string | null;
  readonly startedAt: string | null;
  readonly finishedAt: string | null;
  readonly errors: readonly string[];
}

export interface ViewState {
  readonly showFacets: boolean;
  readonly showField: boolean;
  readonly showSamples: boolean;
  readonly showNeutralPlane: boolean;
  readonly showLabels: boolean;
  readonly clipElement: number | null;
  readonly clipValue: number;
  readonly chartMode: "regret" | "best";
  readonly checkpoint: number;
}

export interface SelectionState {
  readonly optimizerId: OptimizerId | null;
  readonly runSeed: number | null;
  /** Number of evaluations shown (time scrubber), null = all. */
  readonly scrub: number | null;
  readonly inspected: Composition | null;
  readonly inspectedPoint: GridPoint | null;
  /** Temperature (K) of the inspected state (thermal scenarios / sections). */
  readonly inspectedTemperature: number | null;
}

export interface AppState {
  readonly config: BenchmarkConfig;
  readonly reference: ReferenceState;
  readonly benchmark: BenchmarkState;
  readonly view: ViewState;
  readonly selection: SelectionState;
}

export const DEFAULT_BOUNDS: ElementBounds = { min: [0.25, 0, 0, 0], max: [0.6, 1, 1, 1] };

export function defaultParams(): Partial<Record<OptimizerId, OptimizerParams>> {
  return Object.fromEntries(OPTIMIZERS.map((o) => [o.id, { ...o.defaults }]));
}

export function scenarioDefaults(
  id: ScenarioId,
): Pick<BenchmarkConfig, "domainKind" | "useBounds" | "bounds" | "resolution" | "instancePerRun"> {
  const sc = SCENARIOS[id];
  return {
    domainKind: sc.domain.kind,
    useBounds: !!sc.domain.bounds,
    bounds: sc.domain.bounds ?? DEFAULT_BOUNDS,
    resolution: sc.defaultResolution,
    // Random phase systems are meant to be averaged over many instances.
    instancePerRun: !!sc.generator,
  };
}

export const DEFAULT_CONFIG: BenchmarkConfig = {
  scenarioId: "S1",
  scenarioSeed: 0,
  ...scenarioDefaults("S1"),
  algorithms: DEFAULT_SELECTION,
  params: defaultParams(),
  budget: 256,
  seeds: 30,
  seedOffset: 1,
  initialCount: 16,
  workers: 3,
  epsilon: 0.1,
  instancePerRun: false,
};

export const INITIAL_BENCHMARK: BenchmarkState = {
  status: "idle",
  generation: 0,
  total: 0,
  completed: 0,
  partial: 0,
  results: [],
  config: null,
  referenceKey: null,
  startedAt: null,
  finishedAt: null,
  errors: [],
};

export const INITIAL_VIEW: ViewState = {
  showFacets: true,
  showField: false,
  showSamples: true,
  showNeutralPlane: false,
  showLabels: true,
  clipElement: null,
  clipValue: 1,
  chartMode: "regret",
  checkpoint: 256,
};

export function domainSpecOf(c: BenchmarkConfig) {
  return {
    kind: c.domainKind,
    resolution: c.resolution,
    bounds: c.useBounds ? c.bounds : null,
    // Thermal scenarios search the synthesis temperature as well.
    temperature: SCENARIOS[c.scenarioId].thermal?.temperature ?? null,
  };
}

export function referenceKeyOf(c: BenchmarkConfig): string {
  return JSON.stringify([c.scenarioId, c.scenarioSeed, domainSpecOf(c)]);
}

export function buildRunConfigs(c: BenchmarkConfig): RunConfig[] {
  const out: RunConfig[] = [];
  const domain = domainSpecOf(c);
  const instances = c.instancePerRun
    ? instanceSeeds(SCENARIOS[c.scenarioId], c.scenarioSeed, c.seeds)
    : null;
  // Interleave algorithms per seed so partial results stay paired.
  for (let s = 0; s < c.seeds; s++) {
    if (instances && s >= instances.length) break;
    for (const id of c.algorithms) {
      out.push({
        scenarioId: c.scenarioId,
        scenarioSeed: instances ? instances[s]! : c.scenarioSeed,
        domain,
        optimizerId: id,
        params: c.params[id] ?? {},
        budget: c.budget,
        initialCount: c.initialCount,
        runSeed: c.seedOffset + s,
      });
    }
  }
  return out;
}

export type Action =
  | { type: "config"; patch: Partial<BenchmarkConfig> }
  | { type: "scenario"; id: ScenarioId }
  | { type: "param"; optimizerId: OptimizerId; key: string; value: number | boolean }
  | { type: "reference-start" }
  | { type: "reference-progress"; progress: number }
  | { type: "reference-ready"; data: ReferencePayload; key: string }
  | { type: "reference-error"; message: string }
  | {
      type: "bench-start";
      generation: number;
      total: number;
      config: BenchmarkConfig;
      referenceKey: string;
    }
  | { type: "bench-progress"; generation: number; completed: number; partial: number }
  | { type: "bench-result"; generation: number; result: RunResult }
  | { type: "bench-done"; generation: number; cancelled: boolean }
  | { type: "bench-error"; generation: number; message: string }
  | { type: "bench-pause"; paused: boolean }
  | {
      type: "bench-load";
      results: readonly RunResult[];
      config: BenchmarkConfig;
      startedAt: string;
      finishedAt: string | null;
    }
  | { type: "view"; patch: Partial<ViewState> }
  | { type: "select-run"; optimizerId: OptimizerId | null; runSeed: number | null }
  | { type: "scrub"; value: number | null }
  | {
      type: "inspect";
      composition: Composition | null;
      point: GridPoint | null;
      /** Temperature (K); omitted keeps the current one. */
      temperature?: number | null;
    };

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "config":
      return { ...state, config: { ...state.config, ...action.patch } };
    case "scenario":
      return {
        ...state,
        config: { ...state.config, scenarioId: action.id, ...scenarioDefaults(action.id) },
      };
    case "param": {
      const cur = state.config.params[action.optimizerId] ?? {};
      return {
        ...state,
        config: {
          ...state.config,
          params: {
            ...state.config.params,
            [action.optimizerId]: { ...cur, [action.key]: action.value },
          },
        },
      };
    }
    case "reference-start":
      return { ...state, reference: { status: "computing", progress: 0 } };
    case "reference-progress":
      return state.reference.status === "computing"
        ? { ...state, reference: { status: "computing", progress: action.progress } }
        : state;
    case "reference-ready":
      return { ...state, reference: { status: "ready", data: action.data, key: action.key } };
    case "reference-error":
      return { ...state, reference: { status: "error", message: action.message } };
    case "bench-start":
      return {
        ...state,
        benchmark: {
          ...INITIAL_BENCHMARK,
          status: "running",
          generation: action.generation,
          total: action.total,
          config: action.config,
          referenceKey: action.referenceKey,
          startedAt: new Date().toISOString(),
        },
        view: { ...state.view, checkpoint: action.config.budget },
        selection: {
          ...state.selection,
          optimizerId: action.config.algorithms[0] ?? null,
          runSeed: action.config.seedOffset,
          scrub: null,
        },
      };
    case "bench-progress":
      if (action.generation !== state.benchmark.generation) return state;
      return {
        ...state,
        benchmark: { ...state.benchmark, completed: action.completed, partial: action.partial },
      };
    case "bench-result":
      if (action.generation !== state.benchmark.generation) return state;
      return {
        ...state,
        benchmark: { ...state.benchmark, results: [...state.benchmark.results, action.result] },
      };
    case "bench-done":
      if (action.generation !== state.benchmark.generation) return state;
      return {
        ...state,
        benchmark: {
          ...state.benchmark,
          status: action.cancelled ? "cancelled" : state.benchmark.errors.length ? "error" : "done",
          finishedAt: new Date().toISOString(),
        },
      };
    case "bench-error":
      if (action.generation !== state.benchmark.generation) return state;
      return {
        ...state,
        benchmark: { ...state.benchmark, errors: [...state.benchmark.errors, action.message] },
      };
    case "bench-pause":
      if (state.benchmark.status !== "running" && state.benchmark.status !== "paused") return state;
      return {
        ...state,
        benchmark: { ...state.benchmark, status: action.paused ? "paused" : "running" },
      };
    case "bench-load":
      return {
        ...state,
        config: action.config,
        benchmark: {
          ...INITIAL_BENCHMARK,
          status: "done",
          generation: state.benchmark.generation + 1,
          total: action.results.length,
          completed: action.results.length,
          results: action.results,
          config: action.config,
          referenceKey: referenceKeyOf(action.config),
          startedAt: action.startedAt,
          finishedAt: action.finishedAt,
        },
        view: { ...state.view, checkpoint: action.config.budget },
        selection: {
          ...state.selection,
          optimizerId: action.config.algorithms[0] ?? null,
          runSeed: action.config.seedOffset,
          scrub: null,
        },
      };
    case "view":
      return { ...state, view: { ...state.view, ...action.patch } };
    case "select-run":
      return {
        ...state,
        selection: {
          ...state.selection,
          optimizerId: action.optimizerId,
          runSeed: action.runSeed,
          scrub: null,
        },
      };
    case "scrub":
      return { ...state, selection: { ...state.selection, scrub: action.value } };
    case "inspect":
      return {
        ...state,
        selection: {
          ...state.selection,
          inspected: action.composition,
          inspectedPoint: action.point,
          inspectedTemperature:
            action.temperature === undefined
              ? state.selection.inspectedTemperature
              : action.temperature,
        },
      };
  }
}

const SETTINGS_KEY = "phase-opt-poc:settings:v1";

export function loadSettings(): BenchmarkConfig {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return DEFAULT_CONFIG;
    const parsed = JSON.parse(raw) as Partial<BenchmarkConfig>;
    const merged = {
      ...DEFAULT_CONFIG,
      ...parsed,
      params: { ...defaultParams(), ...(parsed.params ?? {}) },
    };
    if (!(merged.scenarioId in SCENARIOS)) return DEFAULT_CONFIG;
    merged.algorithms = merged.algorithms.filter((a) => OPTIMIZERS.some((o) => o.id === a));
    return merged;
  } catch {
    return DEFAULT_CONFIG;
  }
}

export function saveSettings(c: BenchmarkConfig): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(c));
  } catch {
    /* storage may be unavailable (private mode) */
  }
}
