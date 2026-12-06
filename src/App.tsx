import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import type { RunResult } from "./benchmark/runner";
import { summarize } from "./benchmark/summary";
import { createSearchDomain, type SearchDomain } from "./domain/searchDomain";
import { createTruthModel, scenarioVariant, type TruthModel } from "./property/objective";
import { SCENARIOS } from "./property/scenarios";
import { locateFacet } from "./thermodynamics/hull";
import type { OptimizerId } from "./optimizers/types";
import {
  buildRunConfigs,
  domainSpecOf,
  INITIAL_BENCHMARK,
  INITIAL_VIEW,
  loadSettings,
  reducer,
  referenceKeyOf,
  saveSettings,
  type AppState,
} from "./app/state";
import { BenchmarkScheduler, defaultWorkerCount, ReferenceClient } from "./workers/scheduler";
import { saveBenchmark } from "./storage/db";
import { ConfigRail } from "./components/ConfigRail";
import { PhaseView } from "./components/PhaseView";
import { Inspector } from "./components/Inspector";
import { SectionView } from "./components/SectionView";
import { ConvergenceChart } from "./components/ConvergenceChart";
import { ResultsPanel } from "./components/ResultsPanel";
import { APP_COMMIT } from "./app/manifest";

function init(): AppState {
  const config = loadSettings();
  return {
    config: { ...config, workers: config.workers || defaultWorkerCount() },
    reference: { status: "idle" },
    benchmark: INITIAL_BENCHMARK,
    view: { ...INITIAL_VIEW, checkpoint: config.budget },
    selection: {
      optimizerId: null,
      runSeed: null,
      scrub: null,
      inspected: [0.4, 0.08, 0.04, 0.48],
      inspectedPoint: null,
      inspectedTemperature: null,
    },
  };
}

export default function App() {
  const [state, dispatch] = useReducer(reducer, undefined, init);
  const [configOpen, setConfigOpen] = useState(false);
  const [savedVersion, setSavedVersion] = useState(0);
  const chartRef = useRef<SVGSVGElement>(null);
  const schedulerRef = useRef<BenchmarkScheduler | null>(null);
  const referenceRef = useRef<ReferenceClient | null>(null);
  const c = state.config;

  useEffect(() => saveSettings(c), [c]);

  // Main-thread model for display (inspector, hull geometry). Optimizers never run here.
  const { model, modelError } = useMemo((): {
    model: TruthModel | null;
    modelError: string | null;
  } => {
    const v = scenarioVariant(SCENARIOS[c.scenarioId], c.scenarioSeed);
    if (!v.ok) return { model: null, modelError: `Scenario seed rejected: ${v.reason}` };
    try {
      return { model: createTruthModel(v.scenario), modelError: null };
    } catch (e) {
      return { model: null, modelError: (e as Error).message };
    }
  }, [c.scenarioId, c.scenarioSeed]);

  const specKey = JSON.stringify(domainSpecOf(c));
  const domainSpec = useMemo(
    () => JSON.parse(specKey) as ReturnType<typeof domainSpecOf>,
    [specKey],
  );
  const { domain, domainError } = useMemo((): {
    domain: SearchDomain | null;
    domainError: string | null;
  } => {
    try {
      return { domain: createSearchDomain(domainSpec), domainError: null };
    } catch (e) {
      return { domain: null, domainError: (e as Error).message };
    }
  }, [domainSpec]);

  // Reference (exhaustive truth) in a dedicated worker, debounced.
  const refKey = referenceKeyOf(c);
  useEffect(() => {
    if (!domain || modelError) return;
    if (state.reference.status === "ready" && state.reference.key === refKey) return;
    referenceRef.current ??= new ReferenceClient();
    let alive = true;
    const t = setTimeout(() => {
      dispatch({ type: "reference-start" });
      const { promise } = referenceRef.current!.compute(
        c.scenarioId,
        c.scenarioSeed,
        domainSpec,
        (p) => {
          if (alive) dispatch({ type: "reference-progress", progress: p });
        },
      );
      promise
        .then((data) => alive && dispatch({ type: "reference-ready", data, key: refKey }))
        .catch((e: Error) => alive && dispatch({ type: "reference-error", message: e.message }));
    }, 200);
    return () => {
      alive = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refKey, domain, modelError]);

  useEffect(
    () => () => {
      schedulerRef.current?.dispose();
      referenceRef.current?.dispose();
    },
    [],
  );

  const onStart = useCallback(() => {
    if (state.reference.status !== "ready") return;
    if (!schedulerRef.current) {
      schedulerRef.current = new BenchmarkScheduler(c.workers, (ev) => {
        switch (ev.type) {
          case "progress":
            dispatch({
              type: "bench-progress",
              generation: ev.generation,
              completed: ev.completed,
              partial: ev.partial,
            });
            break;
          case "result":
            dispatch({ type: "bench-result", generation: ev.generation, result: ev.result });
            break;
          case "done":
            dispatch({ type: "bench-done", generation: ev.generation, cancelled: ev.cancelled });
            break;
          case "error":
            dispatch({ type: "bench-error", generation: ev.generation, message: ev.message });
            break;
        }
      });
    }
    const sched = schedulerRef.current;
    sched.setWorkerCount(c.workers);
    const configs = buildRunConfigs(c);
    const generation = sched.start(configs);
    dispatch({
      type: "bench-start",
      generation,
      total: configs.length,
      config: c,
      referenceKey: refKey,
    });
  }, [c, refKey, state.reference.status]);

  const onPause = useCallback(() => {
    const paused = state.benchmark.status !== "paused";
    schedulerRef.current?.pause(paused);
    dispatch({ type: "bench-pause", paused });
  }, [state.benchmark.status]);

  const onCancel = useCallback(() => schedulerRef.current?.cancel(), []);

  // Persist finished benchmarks.
  const b = state.benchmark;
  const savedGen = useRef(-1);
  useEffect(() => {
    if (
      b.status !== "done" ||
      !b.config ||
      savedGen.current === b.generation ||
      !model ||
      !b.startedAt
    )
      return;
    if (b.results.length === 0 || b.total !== b.results.length) return;
    savedGen.current = b.generation;
    saveBenchmark(b.config, b.results, {
      createdAt: b.startedAt,
      finishedAt: b.finishedAt,
      fixtureHash: model.fixtureHash,
    })
      .then(() => setSavedVersion((v) => v + 1))
      .catch(() => undefined);
  }, [b, model]);

  // Results belong to the reference of their own config.
  const fStar =
    state.reference.status === "ready" && b.referenceKey === state.reference.key
      ? state.reference.data.best
      : null;
  const groups = useMemo(() => {
    const m = new Map<OptimizerId, RunResult[]>();
    for (const r of b.results) {
      const list = m.get(r.config.optimizerId) ?? [];
      list.push(r);
      m.set(r.config.optimizerId, list);
    }
    return m;
  }, [b.results]);
  const summary = useMemo(
    () =>
      fStar === null
        ? []
        : summarize(groups, { checkpoint: state.view.checkpoint, epsilon: c.epsilon, fStar }),
    [groups, fStar, state.view.checkpoint, c.epsilon],
  );

  const selectedRun = useMemo(
    () =>
      b.results.find(
        (r) =>
          r.config.optimizerId === state.selection.optimizerId &&
          r.config.runSeed === state.selection.runSeed,
      ) ?? null,
    [b.results, state.selection.optimizerId, state.selection.runSeed],
  );

  const facet = useMemo(() => {
    const x = state.selection.inspected;
    if (!x || !model?.hull) return -1;
    return locateFacet(model.hull, x, new Float64Array(4));
  }, [state.selection.inspected, model]);

  const best = summary[0];
  const instanceCount = useMemo(
    () => new Set(b.results.map((r) => r.config.scenarioSeed)).size,
    [b.results],
  );
  const viewMismatch = b.config && referenceKeyOf(b.config) !== refKey && b.results.length > 0;

  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-10 flex h-12 items-center gap-3 overflow-hidden whitespace-nowrap border-b border-border bg-background/95 px-4 backdrop-blur">
        <button
          type="button"
          className="btn btn-sm lg:hidden"
          aria-expanded={configOpen}
          aria-controls="config-rail"
          onClick={() => setConfigOpen((o) => !o)}
        >
          Config
        </button>
        <h1 className="truncate text-[13px] font-semibold tracking-tight sm:text-[14px]">
          Phase Optimization <span className="hidden text-subtle sm:inline">/ Li–P–Ge–S</span>
        </h1>
        <span className="chip hidden sm:inline-flex">synthetic data</span>
        <nav
          className="ml-auto hidden items-center gap-4 text-[13px] text-muted sm:flex"
          aria-label="Sections"
        >
          <a href="#phase-title" className="hover:text-foreground">
            Model
          </a>
          <a href="#sections-title" className="hover:text-foreground">
            Sections
          </a>
          <a href="#convergence-title" className="hover:text-foreground">
            Run
          </a>
          <a href="#results-title" className="hover:text-foreground">
            Results
          </a>
        </nav>
      </header>

      {/* KPIs */}
      <div
        className="flex flex-wrap gap-x-6 gap-y-1 border-b border-border px-4 py-2 text-[12px] text-muted tabular-nums"
        aria-live="polite"
      >
        <span>
          scenario <span className="text-foreground">{SCENARIOS[c.scenarioId].name}</span>
        </span>
        <span>
          reference f*{" "}
          <span className="text-foreground">
            {state.reference.status === "ready" ? state.reference.data.best.toFixed(3) : "…"}
          </span>{" "}
          log₁₀ S/cm
        </span>
        <span>
          best median regret{" "}
          <span className="text-foreground">
            {best ? `${best.medianRegret.toFixed(3)} (${best.optimizerId.toUpperCase()})` : "—"}
          </span>
        </span>
        <span>
          oracle calls{" "}
          <span className="text-foreground">
            {b.results.reduce((a, r) => a + r.truth.length, 0).toLocaleString()}
          </span>
        </span>
        <span className="ml-auto text-subtle">build {APP_COMMIT.slice(0, 7)}</span>
      </div>

      <div className="grid flex-1 grid-cols-1 lg:grid-cols-[300px_minmax(0,1fr)_320px]">
        <aside
          id="config-rail"
          className={`${configOpen ? "block" : "hidden"} border-b border-border lg:block lg:border-b-0 lg:border-r`}
          aria-label="Configuration"
        >
          <ConfigRail
            state={state}
            dispatch={dispatch}
            domainSize={domain?.size ?? null}
            domainError={domainError ?? modelError}
            onStart={onStart}
            onPause={onPause}
            onCancel={onCancel}
          />
        </aside>

        <main className="order-first min-w-0 lg:order-none">
          <PhaseView
            state={state}
            dispatch={dispatch}
            hull={model?.hull ?? null}
            domain={domain}
            facet={facet}
            selectedRun={selectedRun}
          />
          <section
            className="flex flex-col gap-2 border-b border-border px-4 py-4"
            aria-labelledby="sections-title"
          >
            <h2 id="sections-title" className="text-[13px] font-medium">
              Phase-diagram sections
            </h2>
            <SectionView model={model} dispatch={dispatch} />
          </section>
          <div className="lg:hidden">
            <Inspector
              model={model}
              domain={domain}
              inspected={state.selection.inspected}
              temperature={state.selection.inspectedTemperature}
              dispatch={dispatch}
            />
          </div>
          <section
            className="flex flex-col gap-2 border-b border-border px-4 py-4"
            aria-labelledby="convergence-title"
          >
            <div className="flex flex-wrap items-center gap-3">
              <h2 id="convergence-title" className="text-[13px] font-medium">
                Convergence
              </h2>
              <div
                className="flex rounded-md border border-border-strong p-0.5 text-[12px]"
                role="group"
                aria-label="Chart mode"
              >
                {(["regret", "best"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    aria-pressed={state.view.chartMode === m}
                    className={`rounded px-2 py-0.5 ${state.view.chartMode === m ? "bg-surface-2 text-foreground" : "text-muted"}`}
                    onClick={() => dispatch({ type: "view", patch: { chartMode: m } })}
                  >
                    {m === "regret" ? "Regret (log)" : "Best value"}
                  </button>
                ))}
              </div>
              {viewMismatch && (
                <span className="text-[12px] text-warn">
                  Results belong to a different scenario/domain than the current selection.
                </span>
              )}
            </div>
            {b.results.length === 0 ? (
              <p className="py-8 text-center text-[12px] text-muted">
                No runs yet. Default comparison: SA · BO · Random on {SCENARIOS[c.scenarioId].name},{" "}
                {c.seeds} seeds × budget {c.budget}.
              </p>
            ) : fStar === null ? (
              <p className="py-8 text-center text-[12px] text-muted">
                Waiting for the exact reference of this configuration…
              </p>
            ) : (
              <ConvergenceChart
                ref={chartRef}
                groups={groups}
                fStar={fStar}
                mode={state.view.chartMode}
                epsilon={c.epsilon}
                initialCount={b.config?.initialCount ?? c.initialCount}
                sharedReference={instanceCount <= 1}
              />
            )}
            {instanceCount > 1 && (
              <p className="mt-1 text-[11px] text-subtle">
                {instanceCount} problem instances (one per run seed, shared by all algorithms).
                Regret is measured against each instance&apos;s own exact f*; raw best values are
                not comparable across instances.
              </p>
            )}
          </section>
          <ResultsPanel
            state={state}
            dispatch={dispatch}
            summary={summary}
            fStar={fStar}
            fixtureHash={model?.fixtureHash ?? null}
            domain={domain}
            chartRef={chartRef}
            savedVersion={savedVersion}
          />
          <footer className="px-4 py-6 text-[11px] leading-relaxed text-subtle">
            Synthetic, thermodynamically consistent fixed-T,p quaternary model (lower convex hull of
            line compounds) with an artificial conductivity proxy. Phases, energies, conductivities
            and optima are invented for benchmarking and do not reproduce the real Li–P–Ge–S system.
            The reference is the maximum on the finite lattice, not a continuous optimum. No
            algorithm is claimed to win in general.
          </footer>
        </main>

        <aside
          className="hidden border-l border-border lg:block"
          aria-label="Composition inspector"
        >
          <Inspector
            model={model}
            domain={domain}
            inspected={state.selection.inspected}
            temperature={state.selection.inspectedTemperature}
            dispatch={dispatch}
          />
        </aside>
      </div>
    </div>
  );
}
