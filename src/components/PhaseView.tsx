import { useEffect, useMemo, useRef, useState, type Dispatch } from "react";
import type { Composition } from "../domain/composition";
import { ELEMENTS } from "../domain/composition";
import type { SearchDomain } from "../domain/searchDomain";
import type { RunResult } from "../benchmark/runner";
import type { LowerHull } from "../thermodynamics/hull";
import { ALGORITHM_STYLE, sequentialCss } from "../app/colors";
import { downloadDataUrl } from "../app/download";
import type { Action, AppState } from "../app/state";
import { PhaseScene, webglAvailable } from "../visualization/scene";
import { Fallback2D } from "./Fallback2D";
import { OPTIMIZERS } from "../optimizers/registry";
import type { OptimizerId } from "../optimizers/types";

interface Props {
  state: AppState;
  dispatch: Dispatch<Action>;
  hull: LowerHull | null;
  domain: SearchDomain | null;
  facet: number;
  selectedRun: RunResult | null;
}

function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex items-center gap-1.5 text-[12px]">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

function runCompositions(run: RunResult, count: number): Float64Array {
  const n = run.config.domain.resolution;
  const out = new Float64Array(count * 4);
  for (let i = 0; i < count * 4; i++) out[i] = run.points[i]! / n;
  return out;
}

export function PhaseView({ state, dispatch, hull, domain, facet, selectedRun }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<PhaseScene | null>(null);
  const [webgl] = useState(() => webglAvailable());
  const [sceneError, setSceneError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const view = state.view;
  const sel = state.selection;
  const ref = state.reference;
  const reducedMotion = useMemo(
    () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false,
    [],
  );

  useEffect(() => {
    if (!webgl || !host.current) return;
    try {
      const s = new PhaseScene(host.current, view);
      s.setNeutralPlane();
      sceneRef.current = s;
    } catch (e) {
      // WebGL context creation failed (external system): switch to the 2D fallback.
      // eslint-disable-next-line react/set-state-in-effect
      setSceneError((e as Error).message);
    }
    return () => {
      sceneRef.current?.dispose();
      sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [webgl]);

  useEffect(() => {
    const s = sceneRef.current;
    if (s)
      s.onPick = (x: Composition) => dispatch({ type: "inspect", composition: x, point: null });
  }, [dispatch]);

  useEffect(() => sceneRef.current?.setHull(hull), [hull]);
  useEffect(() => sceneRef.current?.setView(view), [view]);

  // Objective field (reference data, display only).
  useEffect(() => {
    const s = sceneRef.current;
    if (!s) return;
    if (ref.status !== "ready" || !domain || ref.data.size !== domain.size) {
      s.setField(null);
      s.setOptimum([]);
      return;
    }
    const comps = new Float64Array(domain.size * 4);
    for (let i = 0; i < domain.size; i++) comps.set(domain.compositionAt(i), 4 * i);
    s.setField({
      compositions: comps,
      values: ref.data.field,
      best: ref.data.best,
      worst: ref.data.worst,
    });
    s.setOptimum(ref.data.argmax.map((i) => domain.compositionAt(i)));
  }, [ref, domain]);

  const budget = selectedRun?.truth.length ?? 0;
  const count = selectedRun ? Math.min(budget, sel.scrub ?? budget) : 0;

  useEffect(() => {
    const s = sceneRef.current;
    if (!s) return;
    if (!selectedRun) {
      s.setSamples(null);
      return;
    }
    let best = -1;
    for (let i = 0; i < count; i++)
      if (best < 0 || selectedRun.truth[i]! > selectedRun.truth[best]!) best = i;
    s.setSamples({
      compositions: runCompositions(selectedRun, count),
      count,
      initialCount: Math.min(selectedRun.config.initialCount, count),
      budget,
      bestIndex: best,
      color: ALGORITHM_STYLE[selectedRun.config.optimizerId].color,
    });
  }, [selectedRun, count, budget]);

  useEffect(() => sceneRef.current?.setInspect(sel.inspected, facet), [sel.inspected, facet]);

  // Time scrubber playback
  useEffect(() => {
    if (!playing || !selectedRun) return;
    const step = Math.max(1, Math.round(budget / (reducedMotion ? 10 : 120)));
    const id = setInterval(
      () => {
        const cur = sel.scrub ?? budget;
        const next = cur >= budget ? 1 : Math.min(budget, cur + step);
        dispatch({ type: "scrub", value: next });
        if (next >= budget) setPlaying(false);
      },
      reducedMotion ? 400 : 50,
    );
    return () => clearInterval(id);
  }, [playing, selectedRun, sel.scrub, budget, dispatch, reducedMotion]);

  const results = state.benchmark.results;
  const seeds = useMemo(
    () => [...new Set(results.map((r) => r.config.runSeed))].sort((a, b) => a - b),
    [results],
  );
  const algos = useMemo(
    () =>
      OPTIMIZERS.map((o) => o.id).filter((id) => results.some((r) => r.config.optimizerId === id)),
    [results],
  );

  const samples2d = useMemo(() => {
    if (!selectedRun) return [];
    const c = runCompositions(selectedRun, count);
    const out: Composition[] = [];
    for (let i = 0; i < count; i++)
      out.push([c[4 * i]!, c[4 * i + 1]!, c[4 * i + 2]!, c[4 * i + 3]!]);
    return out;
  }, [selectedRun, count]);

  const use3d = webgl && !sceneError;

  return (
    <section className="flex flex-col border-b border-border" aria-labelledby="phase-title">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-border px-4 py-2">
        <h2 id="phase-title" className="text-[13px] font-medium">
          Quaternary phase diagram
        </h2>
        <Toggle
          label="Coexistence"
          checked={view.showFacets}
          onChange={(v) => dispatch({ type: "view", patch: { showFacets: v } })}
        />
        <Toggle
          label="Objective field"
          checked={view.showField}
          onChange={(v) => dispatch({ type: "view", patch: { showField: v } })}
        />
        <Toggle
          label="Samples"
          checked={view.showSamples}
          onChange={(v) => dispatch({ type: "view", patch: { showSamples: v } })}
        />
        <Toggle
          label="Neutral plane"
          checked={view.showNeutralPlane}
          onChange={(v) => dispatch({ type: "view", patch: { showNeutralPlane: v } })}
        />
        <Toggle
          label="Labels"
          checked={view.showLabels}
          onChange={(v) => dispatch({ type: "view", patch: { showLabels: v } })}
        />
        <label className="flex items-center gap-1.5 text-[12px]">
          Section
          <select
            className="!h-[26px] !py-0 text-[12px]"
            value={view.clipElement ?? ""}
            onChange={(e) =>
              dispatch({
                type: "view",
                patch: { clipElement: e.target.value === "" ? null : Number(e.target.value) },
              })
            }
          >
            <option value="">none</option>
            {ELEMENTS.map((el, i) => (
              <option key={el} value={i}>
                x_{el} ≤
              </option>
            ))}
          </select>
          {view.clipElement !== null && (
            <>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={view.clipValue}
                aria-label="Section value"
                onChange={(e) =>
                  dispatch({ type: "view", patch: { clipValue: Number(e.target.value) } })
                }
              />
              <span className="w-8 tabular-nums text-muted">{view.clipValue.toFixed(2)}</span>
            </>
          )}
        </label>
        <div className="ml-auto flex gap-2">
          {use3d && (
            <>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => sceneRef.current?.resetCamera()}
              >
                Reset view
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  sceneRef.current && downloadDataUrl("phase-diagram.png", sceneRef.current.toPng())
                }
              >
                PNG
              </button>
            </>
          )}
        </div>
      </div>

      <div className="relative md:h-[500px]">
        {use3d ? (
          <div ref={host} className="relative h-[380px] md:absolute md:inset-0 md:h-auto" />
        ) : (
          <div className="relative h-[380px] p-2 md:absolute md:inset-0 md:h-auto">
            <p className="text-[12px] text-warn">
              WebGL unavailable{sceneError ? ` (${sceneError})` : ""} — showing a 2D projection. Use
              the inspector for exact values.
            </p>
            <Fallback2D
              hull={hull}
              samples={samples2d}
              inspected={sel.inspected}
              onPick={(x) => dispatch({ type: "inspect", composition: x, point: null })}
            />
          </div>
        )}
        <div className="pointer-events-none flex flex-col gap-1 border-t border-border p-2 text-[11px] text-muted md:absolute md:bottom-2 md:left-3 md:rounded md:border-0 md:bg-background/80">
          <div className="flex items-center gap-2">
            <span>log₁₀σ phase / field</span>
            <span
              className="h-2 w-24 rounded"
              style={{
                background: `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map(sequentialCss).join(",")})`,
              }}
            />
            <span>high</span>
          </div>
          <div>
            ○ reference optimum f* · ◆ best so far · grey = shared initial design · translucent
            cells = 4-phase coexistence regions
          </div>
          <div className="text-subtle">
            Orbit: drag · Pan: right-drag / arrow keys · Zoom: wheel · Click: inspect composition
          </div>
        </div>
      </div>

      <div
        className="flex flex-wrap items-center gap-3 border-t border-border px-4 py-2 text-[12px]"
        aria-label="Run history"
      >
        <span className="text-muted">Run</span>
        <select
          className="!h-[26px] !py-0 text-[12px]"
          value={sel.optimizerId ?? ""}
          disabled={algos.length === 0}
          aria-label="Algorithm"
          onChange={(e) =>
            dispatch({
              type: "select-run",
              optimizerId: (e.target.value || null) as OptimizerId | null,
              runSeed: sel.runSeed,
            })
          }
        >
          {algos.length === 0 && <option value="">no runs yet</option>}
          {algos.map((id) => (
            <option key={id} value={id}>
              {OPTIMIZERS.find((o) => o.id === id)!.label}
            </option>
          ))}
        </select>
        <select
          className="!h-[26px] !py-0 text-[12px]"
          value={sel.runSeed ?? ""}
          disabled={seeds.length === 0}
          aria-label="Run seed"
          onChange={(e) =>
            dispatch({
              type: "select-run",
              optimizerId: sel.optimizerId,
              runSeed: Number(e.target.value),
            })
          }
        >
          {seeds.map((s) => (
            <option key={s} value={s}>
              seed {s}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="btn btn-sm"
          disabled={!selectedRun}
          onClick={() => setPlaying((p) => !p)}
          aria-pressed={playing}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <input
          type="range"
          className="min-w-[160px] flex-1"
          min={1}
          max={Math.max(1, budget)}
          value={count || 1}
          disabled={!selectedRun}
          aria-label="Evaluation index"
          onChange={(e) => dispatch({ type: "scrub", value: Number(e.target.value) })}
        />
        <span className="w-28 text-right tabular-nums text-muted">
          {selectedRun ? `${count} / ${budget} evals` : "—"}
        </span>
        {selectedRun && selectedRun.config.scenarioSeed !== state.config.scenarioSeed && (
          <span className="basis-full text-[11px] text-warn">
            This run used problem instance (scenario seed) {selectedRun.config.scenarioSeed}; the
            diagram shows seed {state.config.scenarioSeed}, so its samples are drawn over a
            different phase system.
          </span>
        )}
      </div>
    </section>
  );
}
