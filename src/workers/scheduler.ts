import type { RunConfig, RunResult } from "../benchmark/runner";
import type { DomainSpec } from "../domain/searchDomain";
import type { ScenarioId } from "../property/scenarios";
import type { ReferencePayload, WorkerRequest, WorkerResponse } from "./messages";

export function createBenchmarkWorker(): Worker {
  return new Worker(new URL("./benchmark.worker.ts", import.meta.url), {
    type: "module",
    name: "benchmark",
  });
}

/** Default pool size: max(1, min(4, hardwareConcurrency - 1)); a hint only. */
export function defaultWorkerCount(): number {
  const hc = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 2 : 2;
  return Math.max(1, Math.min(4, hc - 1));
}

export type SchedulerEvent =
  | {
      readonly type: "progress";
      readonly generation: number;
      readonly completed: number;
      readonly total: number;
      readonly partial: number;
    }
  | { readonly type: "result"; readonly generation: number; readonly result: RunResult }
  | { readonly type: "done"; readonly generation: number; readonly cancelled: boolean }
  | { readonly type: "error"; readonly generation: number; readonly message: string };

interface Slot {
  worker: Worker;
  job: { id: number; config: RunConfig } | null;
  fraction: number;
  /** Generation whose cancellation this worker has not yet acknowledged. */
  awaitingAck: number | null;
}

/**
 * Worker pool for independent runs. Each run is serial and deterministic
 * inside one worker; parallelism is across runs, so the worker count cannot
 * change a single run's trace. Results from stale generations are dropped.
 */
export class BenchmarkScheduler {
  private slots: Slot[] = [];
  private pending: { id: number; config: RunConfig }[] = [];
  private generation = 0;
  private completed = 0;
  private total = 0;
  private paused = false;
  private lastEmit = 0;
  private active = false;

  private workerCount: number;
  private readonly onEvent: (ev: SchedulerEvent) => void;

  constructor(workerCount: number, onEvent: (ev: SchedulerEvent) => void) {
    this.workerCount = workerCount;
    this.onEvent = onEvent;
  }

  private attach(slot: Slot, worker: Worker): void {
    slot.worker = worker;
    worker.onmessage = (ev: MessageEvent<WorkerResponse>) => this.handle(slot, ev.data);
    worker.onerror = (ev) => {
      ev.preventDefault();
      this.onEvent({
        type: "error",
        generation: this.generation,
        message: ev.message || "Worker crashed",
      });
      this.replace(slot);
      if (slot.job) this.finishJob(slot);
    };
  }

  private spawn(): Slot {
    const slot = { job: null, fraction: 0, awaitingAck: null } as unknown as Slot;
    this.attach(slot, createBenchmarkWorker());
    return slot;
  }

  /** Terminate and recreate a slot's worker; a job already assigned is re-posted. */
  private replace(slot: Slot): void {
    slot.worker.terminate();
    slot.awaitingAck = null;
    this.attach(slot, createBenchmarkWorker());
    if (slot.job && this.active) {
      slot.worker.postMessage({
        type: "run",
        jobId: slot.job.id,
        generation: this.generation,
        config: slot.job.config,
      } satisfies WorkerRequest);
    }
  }

  private ensurePool(): void {
    while (this.slots.length < this.workerCount) this.slots.push(this.spawn());
    while (this.slots.length > this.workerCount) this.slots.pop()!.worker.terminate();
  }

  setWorkerCount(n: number): void {
    this.workerCount = Math.max(1, Math.min(16, Math.round(n)));
    if (!this.active) this.ensurePool();
  }

  start(configs: readonly RunConfig[]): number {
    this.cancel(false);
    this.generation++;
    this.ensurePool();
    this.pending = configs.map((config, id) => ({ id, config }));
    this.completed = 0;
    this.total = configs.length;
    this.paused = false;
    this.active = true;
    for (const s of this.slots)
      s.worker.postMessage({ type: "pause", paused: false } satisfies WorkerRequest);
    this.dispatch();
    return this.generation;
  }

  private dispatch(): void {
    if (this.paused) return;
    for (const s of this.slots) {
      if (s.job || this.pending.length === 0) continue;
      const job = this.pending.shift()!;
      s.job = job;
      s.fraction = 0;
      s.worker.postMessage({
        type: "run",
        jobId: job.id,
        generation: this.generation,
        config: job.config,
      } satisfies WorkerRequest);
    }
    if (this.active && this.pending.length === 0 && this.slots.every((s) => !s.job)) {
      this.active = false;
      this.onEvent({ type: "done", generation: this.generation, cancelled: false });
    }
  }

  private finishJob(slot: Slot): void {
    slot.job = null;
    slot.fraction = 0;
    this.completed++;
    this.emitProgress(true);
    this.dispatch();
  }

  private emitProgress(force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastEmit < 150) return;
    this.lastEmit = now;
    const partial = this.slots.reduce((a, s) => a + (s.job ? s.fraction : 0), 0);
    this.onEvent({
      type: "progress",
      generation: this.generation,
      completed: this.completed,
      total: this.total,
      partial,
    });
  }

  private handle(slot: Slot, msg: WorkerResponse): void {
    if (
      slot.awaitingAck !== null &&
      (msg.type === "cancelled" || msg.type === "result" || msg.type === "error") &&
      msg.generation === slot.awaitingAck
    ) {
      slot.awaitingAck = null;
    }
    if ("generation" in msg && msg.generation !== undefined && msg.generation !== this.generation)
      return; // stale
    switch (msg.type) {
      case "progress":
        slot.fraction = msg.fraction;
        this.emitProgress(false);
        break;
      case "result":
        this.onEvent({ type: "result", generation: msg.generation, result: msg.result });
        this.finishJob(slot);
        break;
      case "error":
        this.onEvent({ type: "error", generation: this.generation, message: msg.message });
        this.finishJob(slot);
        break;
      case "cancelled":
        slot.job = null;
        break;
      default:
        break;
    }
  }

  pause(paused: boolean): void {
    this.paused = paused;
    for (const s of this.slots)
      s.worker.postMessage({ type: "pause", paused } satisfies WorkerRequest);
    if (!paused) this.dispatch();
  }

  /** Cooperative cancel; workers that do not acknowledge within 2 s are terminated. */
  cancel(emit = true): void {
    if (!this.active) return;
    const gen = this.generation;
    this.pending = [];
    this.active = false;
    for (const s of this.slots) {
      s.worker.postMessage({ type: "cancel", generation: gen } satisfies WorkerRequest);
      s.worker.postMessage({ type: "pause", paused: false } satisfies WorkerRequest);
      if (s.job) {
        s.awaitingAck = gen;
        const watched = s;
        setTimeout(() => {
          if (watched.awaitingAck === gen) this.replace(watched);
        }, 2000);
      }
      s.job = null;
    }
    if (emit) this.onEvent({ type: "done", generation: gen, cancelled: true });
  }

  dispose(): void {
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
  }
}

/** Dedicated reference worker (independent of optimization workers). */
export class ReferenceClient {
  private worker: Worker | null = null;
  private requestId = 0;
  private resolvers = new Map<
    number,
    {
      resolve: (p: ReferencePayload) => void;
      reject: (e: Error) => void;
      onProgress?: (f: number) => void;
    }
  >();

  private ensure(): Worker {
    if (this.worker) return this.worker;
    const w = createBenchmarkWorker();
    w.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      if (msg.type === "reference-progress")
        this.resolvers.get(msg.requestId)?.onProgress?.(msg.done / msg.total);
      if (msg.type === "reference-result") {
        this.resolvers.get(msg.requestId)?.resolve(msg.payload);
        this.resolvers.delete(msg.requestId);
      }
      if (msg.type === "error" && msg.requestId !== undefined) {
        this.resolvers.get(msg.requestId)?.reject(new Error(msg.message));
        this.resolvers.delete(msg.requestId);
      }
    };
    w.onerror = (ev) => {
      ev.preventDefault();
      for (const r of this.resolvers.values())
        r.reject(new Error(ev.message || "Reference worker crashed"));
      this.resolvers.clear();
      w.terminate();
      this.worker = null;
    };
    this.worker = w;
    return w;
  }

  compute(
    scenarioId: ScenarioId,
    scenarioSeed: number,
    domain: DomainSpec,
    onProgress?: (fraction: number) => void,
  ): { id: number; promise: Promise<ReferencePayload> } {
    const id = ++this.requestId;
    const promise = new Promise<ReferencePayload>((resolve, reject) => {
      this.resolvers.set(id, { resolve, reject, onProgress });
    });
    this.ensure().postMessage({
      type: "reference",
      requestId: id,
      scenarioId,
      scenarioSeed,
      domain,
    } satisfies WorkerRequest);
    return { id, promise };
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
  }
}
