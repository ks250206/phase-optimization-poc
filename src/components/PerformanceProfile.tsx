import { useMemo } from "react";
import type { RunResult } from "../benchmark/runner";
import { buildProfiles } from "../benchmark/profile";
import { OPTIMIZERS } from "../optimizers/registry";
import { AlgorithmSwatch } from "./ConfigRail";

interface Props {
  runs: readonly RunResult[];
  workers: number | null;
}

const ms = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(3));
const num = (v: number) =>
  Math.abs(v) >= 1000 || Number.isInteger(v)
    ? v.toFixed(0)
    : Math.abs(v) >= 1
      ? v.toFixed(2)
      : v.toPrecision(3);

/**
 * Per-algorithm computational cost (DESIGN §7.2 secondary metrics): optimizer
 * overhead vs. oracle time per run, cost per proposal, wall-clock spread and
 * mean optimizer-internal diagnostics. Timings come from the worker that ran
 * each run (performance.now()), so they depend on device and worker count.
 */
export function PerformanceProfile({ runs, workers }: Props) {
  const profiles = useMemo(() => buildProfiles(runs), [runs]);
  if (profiles.length === 0) return null;
  const maxElapsed = Math.max(...profiles.map((p) => p.elapsedMs), 1e-9);
  const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency : undefined;
  return (
    <details className="text-[12px]">
      <summary className="cursor-pointer text-muted">Performance profile</summary>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full min-w-[760px] font-mono text-[12px] tabular-nums [&_td]:px-2 [&_th]:px-2">
          <thead className="text-muted">
            <tr className="border-b border-border whitespace-nowrap">
              <th className="py-1 text-left font-normal">Algorithm</th>
              <th className="text-right font-normal">runs</th>
              <th className="text-right font-normal">ms / run</th>
              <th className="text-right font-normal">p95 ms</th>
              <th className="text-right font-normal">optimizer ms</th>
              <th className="text-right font-normal">ms / proposal</th>
              <th className="text-right font-normal">oracle ms</th>
              <th className="w-[180px] text-left font-normal">optimizer · oracle · other</th>
            </tr>
          </thead>
          <tbody>
            {profiles.map((p) => {
              const other = Math.max(0, p.elapsedMs - p.optMs - p.oracleMs);
              const w = (v: number) => `${(100 * v) / maxElapsed}%`;
              return (
                <tr key={p.id} className="border-b border-border/60">
                  <td className="py-1">
                    <span className="flex items-center gap-2 font-sans">
                      <AlgorithmSwatch id={p.id} />
                      {OPTIMIZERS.find((o) => o.id === p.id)?.label}
                    </span>
                  </td>
                  <td className="text-right">{p.runs}</td>
                  <td className="text-right font-medium">{ms(p.elapsedMs)}</td>
                  <td className="text-right">{ms(p.p95ElapsedMs)}</td>
                  <td className="text-right">{ms(p.optMs)}</td>
                  <td className="text-right">{ms(p.optMs / p.proposals)}</td>
                  <td className="text-right">{ms(p.oracleMs)}</td>
                  <td>
                    <div
                      className="flex h-2 w-full overflow-hidden rounded-sm bg-surface-2"
                      role="img"
                      aria-label={`optimizer ${ms(p.optMs)} ms, oracle ${ms(p.oracleMs)} ms, other ${ms(other)} ms`}
                    >
                      <span style={{ width: w(p.optMs), background: "var(--accent)" }} />
                      <span style={{ width: w(p.oracleMs), background: "var(--subtle)" }} />
                      <span style={{ width: w(other), background: "var(--border-strong)" }} />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-[11px] leading-snug text-subtle">
        Means over runs, measured inside the benchmark worker. Optimizer = ask/tell time; oracle =
        truth model evaluation; other = bookkeeping. Bars are scaled to the slowest algorithm.
        Device: {cores ?? "?"} logical cores, {workers ?? "?"} workers. Wall-clock depends on the
        device, the browser and how many workers share the CPU.
      </p>
      <details className="mt-2">
        <summary className="cursor-pointer text-muted">
          Optimizer diagnostics (mean per run)
        </summary>
        <div className="mt-1 grid gap-2 sm:grid-cols-2">
          {profiles
            .filter((p) => p.diagnostics.length > 0)
            .map((p) => (
              <div key={p.id} className="rounded border border-border p-2">
                <div className="mb-1 flex items-center gap-2">
                  <AlgorithmSwatch id={p.id} />
                  <span>{OPTIMIZERS.find((o) => o.id === p.id)?.label}</span>
                </div>
                <dl className="grid grid-cols-[1fr_auto] gap-x-3 font-mono text-[11px]">
                  {p.diagnostics.map(([k, v]) => (
                    <div key={k} className="contents">
                      <dt className="text-muted">{k}</dt>
                      <dd className="text-right tabular-nums">{num(v)}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            ))}
        </div>
      </details>
    </details>
  );
}
