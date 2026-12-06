import { deserializeRun, serializeRun, type SerializedRun } from "../benchmark/export";
import type { RunResult } from "../benchmark/runner";
import type { BenchmarkConfig } from "../app/state";

/**
 * IndexedDB persistence for finished benchmarks.
 * Schema v1: object store "benchmarks" (keyPath "id", index "createdAt").
 */
const DB_NAME = "phase-optimization-poc";
const DB_VERSION = 1;
const STORE = "benchmarks";

export interface SavedBenchmarkMeta {
  readonly id: string;
  readonly createdAt: string;
  readonly finishedAt: string | null;
  readonly label: string;
  readonly fixtureHash: string;
  readonly runCount: number;
}

interface SavedBenchmarkRecord extends SavedBenchmarkMeta {
  readonly config: BenchmarkConfig;
  readonly runs: readonly SerializedRun[];
}

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      // Migration point: switch on event.oldVersion when the schema changes.
      if (!db.objectStoreNames.contains(STORE)) {
        const store = db.createObjectStore(STORE, { keyPath: "id" });
        store.createIndex("createdAt", "createdAt");
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
  });
}

function tx<T>(mode: IDBTransactionMode, fn: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return open().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const t = db.transaction(STORE, mode);
        const req = fn(t.objectStore(STORE));
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
        t.oncomplete = () => db.close();
      }),
  );
}

export async function saveBenchmark(
  config: BenchmarkConfig,
  runs: readonly RunResult[],
  meta: { createdAt: string; finishedAt: string | null; fixtureHash: string },
): Promise<string> {
  const id = `${meta.createdAt}-${Math.round(performance.now())}`;
  const record: SavedBenchmarkRecord = {
    id,
    createdAt: meta.createdAt,
    finishedAt: meta.finishedAt,
    label: `${config.scenarioId} · N=${config.resolution} · ${config.algorithms.join("/")} · ${config.seeds} seeds · B=${config.budget}`,
    fixtureHash: meta.fixtureHash,
    runCount: runs.length,
    config,
    runs: runs.map(serializeRun),
  };
  await tx("readwrite", (s) => s.put(record));
  return id;
}

export async function listBenchmarks(): Promise<SavedBenchmarkMeta[]> {
  const all = await tx<SavedBenchmarkRecord[]>(
    "readonly",
    (s) => s.getAll() as IDBRequest<SavedBenchmarkRecord[]>,
  );
  return all
    .map(({ id, createdAt, finishedAt, label, fixtureHash, runCount }) => ({
      id,
      createdAt,
      finishedAt,
      label,
      fixtureHash,
      runCount,
    }))
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function loadBenchmark(id: string): Promise<{
  config: BenchmarkConfig;
  runs: RunResult[];
  createdAt: string;
  finishedAt: string | null;
  fixtureHash: string;
} | null> {
  const rec = await tx<SavedBenchmarkRecord | undefined>(
    "readonly",
    (s) => s.get(id) as IDBRequest<SavedBenchmarkRecord | undefined>,
  );
  if (!rec) return null;
  return {
    config: rec.config,
    runs: rec.runs.map(deserializeRun),
    createdAt: rec.createdAt,
    finishedAt: rec.finishedAt,
    fixtureHash: rec.fixtureHash,
  };
}

export async function deleteBenchmark(id: string): Promise<void> {
  await tx("readwrite", (s) => s.delete(id));
}
