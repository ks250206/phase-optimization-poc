import { OPTIMIZERS } from "../optimizers/registry";
import type { OptimizerId } from "../optimizers/types";
import type { RunResult } from "./runner";

export interface Profile {
  id: OptimizerId;
  runs: number;
  proposals: number;
  optMs: number;
  oracleMs: number;
  elapsedMs: number;
  p95ElapsedMs: number;
  diagnostics: [string, number][];
}

const mean = (xs: readonly number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

function quantile(xs: readonly number[], q: number): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo]! + (s[hi]! - s[lo]!) * (pos - lo);
}

export function buildProfiles(runs: readonly RunResult[]): Profile[] {
  const groups = new Map<OptimizerId, RunResult[]>();
  for (const r of runs) {
    const g = groups.get(r.config.optimizerId) ?? [];
    g.push(r);
    groups.set(r.config.optimizerId, g);
  }
  const out: Profile[] = [];
  for (const f of OPTIMIZERS) {
    const g = groups.get(f.id);
    if (!g?.length) continue;
    const keys = new Set<string>();
    for (const r of g) for (const k of Object.keys(r.diagnostics)) keys.add(k);
    out.push({
      id: f.id,
      runs: g.length,
      proposals: mean(g.map((r) => Math.max(1, r.config.budget - r.config.initialCount))),
      optMs: mean(g.map((r) => r.optimizerMs)),
      oracleMs: mean(g.map((r) => r.oracleMs)),
      elapsedMs: mean(g.map((r) => r.elapsedMs)),
      p95ElapsedMs: quantile(
        g.map((r) => r.elapsedMs),
        0.95,
      ),
      diagnostics: [...keys]
        .sort()
        .map((k) => [k, mean(g.map((r) => r.diagnostics[k] ?? 0))] as [string, number]),
    });
  }
  return out.sort((a, b) => b.elapsedMs - a.elapsedMs);
}
