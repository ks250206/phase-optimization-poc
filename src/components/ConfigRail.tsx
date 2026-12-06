import type { Dispatch } from "react";
import { ELEMENTS } from "../domain/composition";
import { SCENARIOS, SCENARIO_IDS, type ScenarioId } from "../property/scenarios";
import { OPTIMIZERS } from "../optimizers/registry";
import type { OptimizerId } from "../optimizers/types";
import { ALGORITHM_STYLE } from "../app/colors";
import { fmt } from "../app/download";
import type { Action, AppState } from "../app/state";

const BUDGETS = [32, 64, 128, 256, 512, 1024];

interface Props {
  state: AppState;
  dispatch: Dispatch<Action>;
  domainSize: number | null;
  domainError: string | null;
  onStart: () => void;
  onPause: () => void;
  onCancel: () => void;
}

export function AlgorithmSwatch({ id }: { id: OptimizerId }) {
  const s = ALGORITHM_STYLE[id];
  return (
    <svg width="22" height="10" aria-hidden="true" className="shrink-0">
      <line
        x1="1"
        y1="5"
        x2="21"
        y2="5"
        stroke={s.color}
        strokeWidth="2.5"
        strokeDasharray={s.dash}
      />
    </svg>
  );
}

function Field({
  label,
  children,
  hint,
}: {
  label: string;
  children: React.ReactNode;
  hint?: string;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="label">{label}</span>
      {children}
      {hint && <span className="text-[11px] text-subtle">{hint}</span>}
    </label>
  );
}

export function ConfigRail({
  state,
  dispatch,
  domainSize,
  domainError,
  onStart,
  onPause,
  onCancel,
}: Props) {
  const c = state.config;
  const b = state.benchmark;
  const running = b.status === "running" || b.status === "paused";
  const ref = state.reference;
  const sc = SCENARIOS[c.scenarioId];
  const set = (patch: Partial<AppState["config"]>) => dispatch({ type: "config", patch });
  const resolutions = c.domainKind === "full" ? [50, 100, 200] : [100, 200, 400, 800];
  const progress = b.total ? (b.completed + b.partial) / b.total : 0;
  const tooSmall = c.budget < c.initialCount;

  return (
    <div className="flex flex-col gap-5 p-4">
      <section className="flex flex-col gap-3" aria-labelledby="cfg-scenario">
        <h2 id="cfg-scenario" className="section-title">
          Scenario
        </h2>
        <Field label="Landscape">
          <select
            value={c.scenarioId}
            disabled={running}
            onChange={(e) => dispatch({ type: "scenario", id: e.target.value as ScenarioId })}
          >
            {SCENARIO_IDS.map((id) => (
              <option key={id} value={id}>
                {SCENARIOS[id].name}
              </option>
            ))}
          </select>
        </Field>
        <p className="text-[12px] leading-snug text-muted">{sc.description}</p>
        <Field
          label={c.instancePerRun ? "First scenario seed" : "Scenario seed"}
          hint={
            sc.generator
              ? "Each seed generates a different compound set; the diagram shows this seed."
              : "0 = base fixture; others perturb g and σ (seeded)."
          }
        >
          <input
            type="number"
            min={0}
            step={1}
            value={c.scenarioSeed}
            disabled={running}
            onChange={(e) =>
              set({ scenarioSeed: Math.max(0, Math.round(Number(e.target.value) || 0)) })
            }
          />
        </Field>
        <label className="flex items-start gap-2 text-[13px]">
          <input
            type="checkbox"
            className="mt-0.5"
            checked={c.instancePerRun}
            disabled={running}
            onChange={(e) => set({ instancePerRun: e.target.checked })}
          />
          <span>
            New instance per run seed
            <span className="block text-[11px] leading-snug text-subtle">
              Run seed i uses the i-th accepted scenario seed from the value above (same instance
              for every algorithm). Regret is measured against each instance&apos;s own f*.
            </span>
          </span>
        </label>
      </section>

      <section className="flex flex-col gap-3" aria-labelledby="cfg-domain">
        <h2 id="cfg-domain" className="section-title">
          Domain / grid
        </h2>
        <div className="grid grid-cols-2 gap-2">
          <Field label="Domain">
            <select
              value={c.domainKind}
              disabled={running}
              onChange={(e) => {
                const kind = e.target.value as "full" | "charge-neutral";
                set({ domainKind: kind, resolution: kind === "full" ? 100 : 400 });
              }}
            >
              <option value="full">Full tetrahedron</option>
              <option value="charge-neutral">Charge-neutral</option>
            </select>
          </Field>
          <Field label="Resolution N">
            <select
              value={c.resolution}
              disabled={running}
              onChange={(e) => set({ resolution: Number(e.target.value) })}
            >
              {resolutions.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </Field>
        </div>
        <label className="flex items-center gap-2 text-[13px]">
          <input
            type="checkbox"
            checked={c.useBounds}
            disabled={running}
            onChange={(e) => set({ useBounds: e.target.checked })}
          />
          Element bounds (ROI)
        </label>
        {c.useBounds && (
          <div className="grid grid-cols-[auto_1fr_1fr] items-center gap-x-2 gap-y-1 text-[12px]">
            <span />
            <span className="label">min</span>
            <span className="label">max</span>
            {ELEMENTS.map((el, i) => (
              <div key={el} className="contents">
                <span className="text-muted">{el}</span>
                {(["min", "max"] as const).map((side) => (
                  <input
                    key={side}
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    aria-label={`${el} ${side} fraction`}
                    value={c.bounds[side][i]}
                    disabled={running}
                    onChange={(e) => {
                      const v = Math.min(1, Math.max(0, Number(e.target.value) || 0));
                      const arr = [...c.bounds[side]] as [number, number, number, number];
                      arr[i] = v;
                      set({ bounds: { ...c.bounds, [side]: arr } });
                    }}
                  />
                ))}
              </div>
            ))}
          </div>
        )}
        <p className="text-[12px] text-muted tabular-nums">
          {domainError ? (
            <span className="text-danger">{domainError}</span>
          ) : (
            <>
              |D| = {domainSize?.toLocaleString() ?? "…"} feasible points
              {sc.thermal && (
                <>
                  {" "}
                  (compositions × {sc.thermal.temperature.levels} synthesis temperatures,{" "}
                  {sc.thermal.temperature.min}–{sc.thermal.temperature.max} K)
                </>
              )}
              {ref.status === "ready" && (
                <>
                  {" "}
                  · f* = {fmt(ref.data.best)} ({ref.data.argmax.length} pt)
                </>
              )}
              {ref.status === "computing" && <> · reference {Math.round(ref.progress * 100)}%</>}
              {ref.status === "error" && <span className="text-danger"> · {ref.message}</span>}
            </>
          )}
        </p>
      </section>

      <section className="flex flex-col gap-2" aria-labelledby="cfg-algos">
        <h2 id="cfg-algos" className="section-title">
          Algorithms
        </h2>
        <p className="text-[11px] text-subtle">SA and BO are mandatory comparison targets.</p>
        {OPTIMIZERS.map((o) => {
          const on = c.algorithms.includes(o.id);
          return (
            <div key={o.id} className="flex flex-col">
              <div className="flex items-center gap-2">
                <input
                  id={`algo-${o.id}`}
                  type="checkbox"
                  checked={on}
                  disabled={running}
                  onChange={(e) =>
                    set({
                      algorithms: e.target.checked
                        ? OPTIMIZERS.filter(
                            (x) => x.id === o.id || c.algorithms.includes(x.id),
                          ).map((x) => x.id)
                        : c.algorithms.filter((a) => a !== o.id),
                    })
                  }
                />
                <AlgorithmSwatch id={o.id} />
                <label
                  htmlFor={`algo-${o.id}`}
                  className="flex-1 text-[13px]"
                  title={o.description}
                >
                  {o.label}
                </label>
                <span className="font-mono text-[11px] text-subtle">{o.short}</span>
              </div>
              {on && o.paramSpecs.length > 0 && (
                <details className="ml-6 mt-1">
                  <summary className="cursor-pointer text-[12px] text-muted">Parameters</summary>
                  <div className="mt-1 grid grid-cols-2 gap-2">
                    {o.paramSpecs.map((p) =>
                      p.kind === "boolean" ? (
                        <label
                          key={p.key}
                          className="col-span-2 flex items-center gap-2 text-[12px] text-muted"
                        >
                          <input
                            type="checkbox"
                            disabled={running}
                            checked={(c.params[o.id]?.[p.key] ?? o.defaults[p.key]) !== false}
                            onChange={(e) =>
                              dispatch({
                                type: "param",
                                optimizerId: o.id,
                                key: p.key,
                                value: e.target.checked,
                              })
                            }
                          />
                          {p.label}
                        </label>
                      ) : (
                        <Field key={p.key} label={p.label}>
                          <input
                            type="number"
                            min={p.min}
                            max={p.max}
                            step={p.step}
                            disabled={running}
                            value={Number(c.params[o.id]?.[p.key] ?? o.defaults[p.key])}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (Number.isFinite(v))
                                dispatch({
                                  type: "param",
                                  optimizerId: o.id,
                                  key: p.key,
                                  value: v,
                                });
                            }}
                          />
                        </Field>
                      ),
                    )}
                  </div>
                </details>
              )}
            </div>
          );
        })}
      </section>

      <section className="flex flex-col gap-3" aria-labelledby="cfg-protocol">
        <h2 id="cfg-protocol" className="section-title">
          Budget / seeds
        </h2>
        <div className="grid grid-cols-2 gap-2">
          <Field label="Budget (evals)">
            <select
              value={c.budget}
              disabled={running}
              onChange={(e) => set({ budget: Number(e.target.value) })}
            >
              {BUDGETS.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Run seeds">
            <input
              type="number"
              min={1}
              max={100}
              value={c.seeds}
              disabled={running}
              onChange={(e) =>
                set({ seeds: Math.min(100, Math.max(1, Math.round(Number(e.target.value) || 1))) })
              }
            />
          </Field>
          <Field label="Initial design">
            <input
              type="number"
              min={1}
              max={64}
              value={c.initialCount}
              disabled={running}
              onChange={(e) =>
                set({
                  initialCount: Math.min(64, Math.max(1, Math.round(Number(e.target.value) || 1))),
                })
              }
            />
          </Field>
          <Field label="First run seed">
            <input
              type="number"
              min={0}
              value={c.seedOffset}
              disabled={running}
              onChange={(e) =>
                set({ seedOffset: Math.max(0, Math.round(Number(e.target.value) || 0)) })
              }
            />
          </Field>
          <Field label="Success ε (log10)">
            <input
              type="number"
              min={0}
              step={0.01}
              value={c.epsilon}
              onChange={(e) => set({ epsilon: Math.max(0, Number(e.target.value) || 0) })}
            />
          </Field>
          <Field label="Workers">
            <input
              type="number"
              min={1}
              max={16}
              value={c.workers}
              disabled={running}
              onChange={(e) =>
                set({ workers: Math.min(16, Math.max(1, Math.round(Number(e.target.value) || 1))) })
              }
            />
          </Field>
        </div>
        {tooSmall && (
          <p className="text-[12px] text-danger">Budget must be ≥ initial design size.</p>
        )}
        <p className="text-[11px] text-subtle">
          {c.algorithms.length * c.seeds} runs · same initial design, budget and feasible set for
          every algorithm.
        </p>
      </section>

      <section className="flex flex-col gap-2" aria-label="Run controls">
        <div className="flex gap-2">
          <button
            type="button"
            className="btn btn-primary flex-1"
            disabled={
              running ||
              ref.status !== "ready" ||
              c.algorithms.length === 0 ||
              tooSmall ||
              !!domainError
            }
            onClick={onStart}
          >
            Start
          </button>
          <button type="button" className="btn" disabled={!running} onClick={onPause}>
            {b.status === "paused" ? "Resume" : "Pause"}
          </button>
          <button type="button" className="btn" disabled={!running} onClick={onCancel}>
            Cancel
          </button>
        </div>
        {(running || b.status !== "idle") && (
          <div className="flex flex-col gap-1" aria-live="polite">
            <div
              className="h-1.5 w-full overflow-hidden rounded bg-surface-2"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(progress * 100)}
            >
              <div
                className="h-full bg-foreground transition-[width]"
                style={{ width: `${progress * 100}%` }}
              />
            </div>
            <span className="text-[12px] text-muted tabular-nums">
              {b.status} · {b.completed}/{b.total} runs
            </span>
          </div>
        )}
        {b.errors.length > 0 && (
          <div className="rounded border border-danger/40 p-2 text-[12px] text-danger" role="alert">
            {b.errors.slice(-3).map((e, i) => (
              <div key={i}>{e}</div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
