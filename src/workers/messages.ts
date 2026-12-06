import type { DomainSpec } from "../domain/searchDomain";
import type { ScenarioId } from "../property/scenarios";
import type { RunConfig, RunResult } from "../benchmark/runner";

export interface ReferencePayload {
  readonly best: number;
  readonly worst: number;
  readonly argmax: readonly number[];
  readonly field: Float64Array;
  readonly size: number;
  readonly elapsedMs: number;
  readonly fixtureHash: string;
}

export type WorkerRequest =
  | {
      readonly type: "reference";
      readonly requestId: number;
      readonly scenarioId: ScenarioId;
      readonly scenarioSeed: number;
      readonly domain: DomainSpec;
    }
  | {
      readonly type: "run";
      readonly jobId: number;
      readonly generation: number;
      readonly config: RunConfig;
    }
  | { readonly type: "cancel"; readonly generation: number }
  | { readonly type: "pause"; readonly paused: boolean };

export type WorkerResponse =
  | {
      readonly type: "reference-progress";
      readonly requestId: number;
      readonly done: number;
      readonly total: number;
    }
  | {
      readonly type: "reference-result";
      readonly requestId: number;
      readonly payload: ReferencePayload;
    }
  | {
      readonly type: "progress";
      readonly jobId: number;
      readonly generation: number;
      readonly fraction: number;
    }
  | {
      readonly type: "result";
      readonly jobId: number;
      readonly generation: number;
      readonly result: RunResult;
    }
  | { readonly type: "cancelled"; readonly jobId: number; readonly generation: number }
  | {
      readonly type: "error";
      readonly jobId?: number;
      readonly requestId?: number;
      readonly generation?: number;
      readonly message: string;
    };
