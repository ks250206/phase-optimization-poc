import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject } from "react";
import type { AlgorithmSummary } from "../benchmark/summary";
import {
  buildExportDocument,
  deserializeRun,
  parseExportDocument,
  runsToCsv,
  summaryToCsv,
} from "../benchmark/export";
import {
  deleteBenchmark,
  listBenchmarks,
  loadBenchmark,
  type SavedBenchmarkMeta,
} from "../storage/db";
import { buildManifest } from "../app/manifest";
import { downloadText, fmt } from "../app/download";
import type { Action, AppState, BenchmarkConfig } from "../app/state";
import { OPTIMIZERS } from "../optimizers/registry";
import type { OptimizerId } from "../optimizers/types";
import { AlgorithmSwatch } from "./ConfigRail";
import { PerformanceProfile } from "./PerformanceProfile";
import type { SearchDomain } from "../domain/searchDomain";

interface Props {
  state: AppState;
  dispatch: Dispatch<Action>;
  summary: readonly AlgorithmSummary[];
  fStar: number | null;
  fixtureHash: string | null;
  domain: SearchDomain | null;
  chartRef: RefObject<SVGSVGElement | null>;
  savedVersion: number;
}

const label = (id: string) => OPTIMIZERS.find((o) => o.id === id)?.label ?? id;

export function ResultsPanel({
  state,
  dispatch,
  summary,
  fStar,
  fixtureHash,
  domain,
  chartRef,
  savedVersion,
}: Props) {
  const b = state.benchmark;
  const runs = b.results;
  const cfg = b.config;
  const [saved, setSaved] = useState<SavedBenchmarkMeta[]>([]);
  const [message, setMessage] = useState<string | null>(null);
  const [importedHash, setImportedHash] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(() => {
    listBenchmarks()
      .then(setSaved)
      .catch(() => setSaved([]));
  }, []);
  useEffect(refresh, [refresh, savedVersion]);

  const stamp = () => new Date().toISOString().replace(/[:.]/g, "-");
  const checkpoints = [32, 64, 128, 256, 512, 1024].filter((c) => !cfg || c <= cfg.budget);

  const exportJson = () => {
    if (!cfg || fStar === null || !fixtureHash || !domain) return;
    const manifest = buildManifest(cfg, fixtureHash, runs, b.startedAt, b.finishedAt);
    const ref = state.reference.status === "ready" ? state.reference.data : null;
    const doc = buildExportDocument(
      manifest,
      {
        best: fStar,
        argmax: (ref?.argmax ?? []).map((i) => domain.pointAt(i).map((v) => v ?? 0)),
        domainSize: domain.size,
      },
      runs,
    );
    downloadText(
      `benchmark-${cfg.scenarioId}-${stamp()}.json`,
      JSON.stringify(doc),
      "application/json",
    );
  };

  const importJson = async (file: File) => {
    try {
      const doc = parseExportDocument(await file.text());
      const m = doc.manifest as Partial<{ fixtureHash: string; scenarioId: string }>;
      const loaded = doc.runs.map(deserializeRun);
      if (loaded.length === 0) throw new Error("No runs in file.");
      const first = loaded[0]!.config;
      const algorithms = [...new Set(loaded.map((r) => r.config.optimizerId))] as OptimizerId[];
      const seeds = [...new Set(loaded.map((r) => r.config.runSeed))];
      const config: BenchmarkConfig = {
        ...state.config,
        scenarioId: first.scenarioId,
        scenarioSeed: first.scenarioSeed,
        domainKind: first.domain.kind,
        useBounds: !!first.domain.bounds,
        bounds: first.domain.bounds ?? state.config.bounds,
        resolution: first.domain.resolution,
        algorithms,
        budget: first.budget,
        initialCount: first.initialCount,
        seeds: seeds.length,
        seedOffset: Math.min(...seeds),
      };
      dispatch({
        type: "bench-load",
        results: loaded,
        config,
        startedAt: new Date().toISOString(),
        finishedAt: null,
      });
      setImportedHash(m.fixtureHash ?? null);
      setMessage(
        `Imported ${loaded.length} runs (schema v1, model hash ${m.fixtureHash ?? "unknown"}).`,
      );
    } catch (e) {
      setMessage(`Import failed: ${(e as Error).message}`);
    }
  };

  const hashMismatch =
    importedHash !== null && fixtureHash !== null && importedHash !== fixtureHash;

  return (
    <section className="flex flex-col gap-3 px-4 py-4" aria-labelledby="results-title">
      <div className="flex flex-wrap items-center gap-3">
        <h2 id="results-title" className="text-[13px] font-medium">
          Algorithm ranking
        </h2>
        <label className="flex items-center gap-1.5 text-[12px] text-muted">
          checkpoint
          <select
            className="!h-[26px] !py-0 text-[12px]"
            value={state.view.checkpoint}
            onChange={(e) =>
              dispatch({ type: "view", patch: { checkpoint: Number(e.target.value) } })
            }
          >
            {checkpoints.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <div className="ml-auto flex flex-wrap gap-2">
          <button
            type="button"
            className="btn btn-sm"
            disabled={!runs.length || fStar === null}
            onClick={exportJson}
          >
            Export JSON
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={!runs.length || fStar === null}
            onClick={() => downloadText(`runs-${stamp()}.csv`, runsToCsv(runs, fStar!), "text/csv")}
          >
            Runs CSV
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={!summary.length}
            onClick={() =>
              downloadText(
                `summary-${stamp()}.csv`,
                summaryToCsv(summary, state.config.epsilon),
                "text/csv",
              )
            }
          >
            Summary CSV
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={!summary.length}
            onClick={() => {
              const svg = chartRef.current;
              if (!svg) return;
              const clone = svg.cloneNode(true) as SVGSVGElement;
              const css = getComputedStyle(document.documentElement);
              let text = new XMLSerializer().serializeToString(clone);
              for (const v of [
                "--bg",
                "--fg",
                "--muted",
                "--subtle",
                "--plot-grid",
                "--border-strong",
                "--ok",
                "--danger",
              ]) {
                text = text.replaceAll(`var(${v})`, css.getPropertyValue(v).trim());
              }
              downloadText(`convergence-${stamp()}.svg`, text, "image/svg+xml");
            }}
          >
            Chart SVG
          </button>
          <button type="button" className="btn btn-sm" onClick={() => fileRef.current?.click()}>
            Import JSON
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void importJson(f);
              e.target.value = "";
            }}
          />
        </div>
      </div>
      {message && <p className="text-[12px] text-muted">{message}</p>}
      {hashMismatch && (
        <p className="text-[12px] text-danger" role="alert">
          Model hash mismatch: the imported runs were produced with fixture {importedHash}, the
          current model is {fixtureHash}. Regrets may be invalid.
        </p>
      )}

      {summary.length === 0 ? (
        <p className="text-[12px] text-muted">
          Run a benchmark to see medians, IQR, bootstrap CIs and paired comparisons.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[980px] text-[12px] tabular-nums [&_td]:px-2 [&_th]:whitespace-nowrap [&_th]:px-2">
            <thead className="text-muted">
              <tr className="border-b border-border">
                <th className="py-1 text-left font-normal">#</th>
                <th className="text-left font-normal">Algorithm</th>
                <th className="text-right font-normal">runs</th>
                <th className="text-right font-normal">median regret</th>
                <th className="text-right font-normal">IQR</th>
                <th className="text-right font-normal">95% CI (median)</th>
                <th className="text-right font-normal">success ≤ ε</th>
                <th className="text-right font-normal">AUC</th>
                <th className="text-right font-normal">t→target</th>
                <th className="text-right font-normal">rec. regret</th>
                <th className="text-right font-normal">unique / dup</th>
                <th className="text-right font-normal">opt. ms</th>
                <th className="text-right font-normal">Δ vs best (Holm p)</th>
              </tr>
            </thead>
            <tbody>
              {summary.map((s, i) => (
                <tr key={s.optimizerId} className="border-b border-border">
                  <td className="py-1 text-muted">{i + 1}</td>
                  <td>
                    <span className="flex items-center gap-1.5">
                      <AlgorithmSwatch id={s.optimizerId as OptimizerId} />
                      {label(s.optimizerId)}
                    </span>
                  </td>
                  <td className="text-right">{s.runs}</td>
                  <td className="text-right font-medium">{fmt(s.medianRegret)}</td>
                  <td className="text-right">
                    {fmt(s.q1)}–{fmt(s.q3)}
                  </td>
                  <td className="text-right">
                    [{fmt(s.ci[0])}, {fmt(s.ci[1])}]
                  </td>
                  <td className="text-right">{(s.successRate * 100).toFixed(0)}%</td>
                  <td className="text-right">{fmt(s.medianAuc)}</td>
                  <td className="text-right">
                    {Number.isFinite(s.medianTimeToTarget) ? s.medianTimeToTarget : "censored"}
                    <span className="text-subtle">
                      {" "}
                      ({s.reached}/{s.runs})
                    </span>
                  </td>
                  <td className="text-right">{fmt(s.medianRecommendedRegret)}</td>
                  <td className="text-right">
                    {s.meanUnique.toFixed(0)} / {s.meanDuplicates.toFixed(0)}
                  </td>
                  <td className="text-right">{s.meanOptimizerMs.toFixed(0)}</td>
                  <td className="text-right">
                    {s.vsBest ? (
                      <>
                        +{fmt(s.vsBest.diff)}{" "}
                        <span className={s.vsBest.pHolm < 0.05 ? "" : "text-subtle"}>
                          (p={s.vsBest.pHolm.toFixed(3)})
                        </span>
                      </>
                    ) : (
                      <span className="text-subtle">best</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-[11px] leading-snug text-subtle">
            Regret r_n = f* − max true f over evaluated points (initial design included), in log₁₀
            S/cm. CI: percentile bootstrap of the median. Δ vs best: paired (same run seed)
            bootstrap of the mean regret difference, two-sided p, Holm-corrected. AUC = Σ r_n /
            budget. t→target: first n with r_n ≤ ε (censored if never). Rec. regret uses each
            optimizer's recommended point (differs from explored best only with noise). A single
            seed is never a representative result.
          </p>
        </div>
      )}

      <PerformanceProfile runs={runs} workers={cfg?.workers ?? null} />

      <details className="text-[12px]">
        <summary className="cursor-pointer text-muted">
          Saved benchmarks (IndexedDB, this browser)
        </summary>
        {saved.length === 0 ? (
          <p className="mt-1 text-subtle">None yet. Finished benchmarks are saved automatically.</p>
        ) : (
          <ul className="mt-1 flex flex-col gap-1">
            {saved.map((s) => (
              <li key={s.id} className="flex items-center gap-2 border-b border-border py-1">
                <span className="flex-1">
                  {s.label}{" "}
                  <span className="text-subtle">
                    · {new Date(s.createdAt).toLocaleString()} · {s.runCount} runs
                  </span>
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={async () => {
                    const rec = await loadBenchmark(s.id);
                    if (rec)
                      dispatch({
                        type: "bench-load",
                        results: rec.runs,
                        config: rec.config,
                        startedAt: rec.createdAt,
                        finishedAt: rec.finishedAt,
                      });
                  }}
                >
                  Load
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={async () => {
                    await deleteBenchmark(s.id);
                    refresh();
                  }}
                >
                  Delete
                </button>
              </li>
            ))}
          </ul>
        )}
      </details>
    </section>
  );
}
