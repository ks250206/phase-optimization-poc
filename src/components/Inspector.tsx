import { useState, type Dispatch } from "react";
import { ELEMENTS, charge, type Composition, type GridPoint } from "../domain/composition";
import type { SearchDomain } from "../domain/searchDomain";
import { objectiveDetails, type TruthModel } from "../property/objective";
import { solveEquilibrium } from "../thermodynamics/equilibrium";
import { T_REF } from "../thermodynamics/thermal";
import { fmt } from "../app/download";
import type { Action } from "../app/state";

interface Props {
  model: TruthModel | null;
  domain: SearchDomain | null;
  inspected: Composition | null;
  /** Temperature (K) for thermal scenarios; null = default. */
  temperature: number | null;
  dispatch: Dispatch<Action>;
}

export function Inspector({ model, domain, inspected, temperature, dispatch }: Props) {
  const n = domain?.resolution ?? 100;
  const [counts, setCounts] = useState<number[]>([40, 8, 4, 48]);
  const [source, setSource] = useState<{ x: Composition | null; n: number }>({ x: null, n });
  if (inspected && (source.x !== inspected || source.n !== n)) {
    // Adjust the local draft when the inspected composition changes (render-phase update).
    setSource({ x: inspected, n });
    setCounts(inspected.map((v) => Math.round(v * n)));
  }

  const sum = counts.reduce((a, b) => a + b, 0);
  const apply = (k: number[]) => {
    const s = k.reduce((a, b) => a + b, 0);
    if (s <= 0 || k.some((v) => v < 0)) return;
    dispatch({
      type: "inspect",
      composition: k.map((v) => v / s) as unknown as Composition,
      point: null,
    });
  };

  const x = inspected;
  const hull = model?.hull ?? null;
  // Thermal scenarios: the state at the chosen synthesis temperature.
  const thermal = model?.scenario.thermal && model.thermal ? model.thermal : null;
  const axis = model?.scenario.thermal?.temperature;
  const temp = temperature ?? (axis ? Math.round((axis.min + axis.max) / 2) : T_REF);
  const teq = x && thermal ? thermal.solve(x, temp) : null;
  const eq = x && hull && !thermal ? solveEquilibrium(hull, x) : null;
  const details = x && model ? objectiveDetails(model, x, thermal ? temp : undefined) : null;
  const latticeK = x ? x.map((v) => v * n) : null;
  const onLattice = latticeK?.every((v) => Math.abs(v - Math.round(v)) < 1e-9) ?? false;
  const feasible =
    onLattice && domain
      ? domain.isValid(domain.withLevel(latticeK!.map(Math.round) as unknown as GridPoint, 0))
      : false;

  return (
    <div className="flex flex-col gap-4 p-4" aria-labelledby="insp-title">
      <h2 id="insp-title" className="section-title">
        Composition inspector
      </h2>
      <form
        className="flex flex-col gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          apply(counts);
        }}
      >
        <div className="grid grid-cols-4 gap-1.5">
          {ELEMENTS.map((el, i) => (
            <label key={el} className="flex flex-col gap-0.5">
              <span className="label">{el}</span>
              <input
                type="number"
                min={0}
                step={1}
                value={counts[i]}
                aria-label={`${el} atom count`}
                onChange={(e) => {
                  const v = Math.max(0, Math.round(Number(e.target.value) || 0));
                  setCounts((c) => c.map((old, j) => (j === i ? v : old)));
                }}
              />
            </label>
          ))}
        </div>
        {thermal && (
          <label className="flex items-center gap-2 text-[12px]">
            <span className="label">Temperature (K)</span>
            <input
              type="number"
              className="w-24"
              min={200}
              max={2000}
              step={10}
              value={temp}
              aria-label="Inspector temperature in kelvin"
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v) && v >= 200 && v <= 2000)
                  dispatch({ type: "inspect", composition: x, point: null, temperature: v });
              }}
            />
          </label>
        )}
        <div className="flex items-center justify-between text-[12px] text-muted tabular-nums">
          <span>
            Σ = {sum} {sum !== n && <span className="text-warn">(N = {n}; normalised)</span>}
          </span>
          <div className="flex gap-1.5">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!domain}
              onClick={() => {
                if (!domain) return;
                const p = domain.repair(counts.map((v) => v / Math.max(1, sum)));
                const k = [p[0], p[1], p[2], p[3]];
                setCounts(k);
                apply(k);
              }}
            >
              Snap to domain
            </button>
            <button type="submit" className="btn btn-sm btn-primary">
              Inspect
            </button>
          </div>
        </div>
      </form>

      {!x && <p className="text-[12px] text-muted">Click in the 3D view or enter atom counts.</p>}
      {x && (
        <div className="flex flex-col gap-3 text-[13px]">
          <dl className="grid grid-cols-4 gap-1 tabular-nums">
            {ELEMENTS.map((el, i) => (
              <div key={el} className="flex flex-col">
                <dt className="label">x_{el}</dt>
                <dd>{x[i]!.toFixed(4)}</dd>
              </div>
            ))}
          </dl>
          <div className="flex flex-wrap gap-1.5">
            <span className="chip">{onLattice ? `on N=${n} lattice` : "off-lattice"}</span>
            <span className="chip">
              {feasible ? "feasible in domain" : "outside search domain"}
            </span>
            {onLattice && <span className="chip">charge {charge(latticeK!.map(Math.round))}</span>}
          </div>

          {teq && thermal && (
            <div>
              <h3 className="label mb-1">Equilibrium at {temp} K (solids + liquid)</h3>
              <table className="w-full text-[12px] tabular-nums">
                <thead className="text-muted">
                  <tr>
                    <th className="text-left font-normal">Phase</th>
                    <th className="text-right font-normal">λ atomic</th>
                    <th className="text-right font-normal">composition</th>
                  </tr>
                </thead>
                <tbody>
                  {teq.phases.map((p) => (
                    <tr key={p.id} className="border-t border-border">
                      <td>
                        {p.kind === "solid"
                          ? thermal.phases[p.index]!.formula
                          : `${p.id} (melt → glass)`}
                      </td>
                      <td className="text-right">{p.atomic.toFixed(4)}</td>
                      <td className="text-right text-muted">
                        {p.kind === "liquid"
                          ? p.composition.map((v) => v.toFixed(2)).join(" ")
                          : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-1 text-[11px] text-subtle">
                The assemblage at the synthesis temperature is quenched: a liquid becomes a glass
                (log σ from its Li fraction). G = {teq.gibbs.toFixed(5)} eV/atom.
              </p>
            </div>
          )}
          {eq && !eq.ok && <p className="text-[12px] text-danger">{eq.error}</p>}
          {eq && eq.ok && (
            <>
              <div>
                <h3 className="label mb-1">Equilibrium phases (fixed T, p)</h3>
                <table className="w-full text-[12px] tabular-nums">
                  <thead className="text-muted">
                    <tr>
                      <th className="text-left font-normal">Phase</th>
                      <th className="text-right font-normal">λ atomic</th>
                      <th className="text-right font-normal">φ volume</th>
                      <th className="text-right font-normal">log σ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {eq.value.fractions.map((f) => {
                      const ph = hull!.phases[f.index]!;
                      return (
                        <tr key={f.id} className="border-t border-border">
                          <td>{ph.formula}</td>
                          <td className="text-right">{f.atomic.toFixed(4)}</td>
                          <td className="text-right">{f.volume.toFixed(4)}</td>
                          <td className="text-right">{ph.logSigma.toFixed(2)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <p className="mt-1 text-[11px] text-subtle">
                  {eq.value.fractions.length}-phase region (F = 4 − P ={" "}
                  {4 - eq.value.fractions.length} at fixed T, p).
                </p>
              </div>
              <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-[12px] tabular-nums">
                <dt className="text-muted">G_eq (eV/atom)</dt>
                <dd className="text-right">{eq.value.gibbs.toFixed(5)}</dd>
                <dt className="text-muted">μ (Li, P, Ge, S)</dt>
                <dd className="text-right">
                  {eq.value.chemicalPotential.map((m) => m.toFixed(3)).join(", ")}
                </dd>
                <dt className="text-muted">mass-balance residual</dt>
                <dd className="text-right">{eq.value.residual.toExponential(1)}</dd>
                <dt className="text-muted">duality gap</dt>
                <dd className="text-right">{eq.value.dualityGap.toExponential(1)}</dd>
              </dl>
            </>
          )}
          {details && (
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1 border-t border-border pt-2 text-[12px] tabular-nums">
              <dt className="font-medium">f (log₁₀σ proxy)</dt>
              <dd className="text-right font-medium">{fmt(details.value, 4)}</dd>
              <dt className="text-muted">Σ φ log σ</dt>
              <dd className="text-right">{fmt(details.logSigmaMix, 4)}</dd>
              <dt className="text-muted">− β(1 − Σφ²)</dt>
              <dd className="text-right">{fmt(-details.penalty, 4)}</dd>
              {details.bonus !== 0 && (
                <>
                  <dt className="text-muted">+ interface bonus</dt>
                  <dd className="text-right">{fmt(details.bonus, 4)}</dd>
                </>
              )}
            </dl>
          )}
          <p className="text-[11px] text-subtle">
            μ are supporting-plane slopes vs. elemental references, not measured electrochemical
            potentials. All values synthetic.
          </p>
        </div>
      )}

      {hull && (
        <div>
          <h3 className="label mb-1">Phase stability (E_hull, eV/atom)</h3>
          <table className="w-full text-[12px] tabular-nums">
            <tbody>
              {hull.phases.map((ph, i) => (
                <tr key={ph.id} className="border-t border-border">
                  <td>
                    {ph.formula}
                    {ph.synthetic && <span className="ml-1 text-subtle">(synthetic)</span>}
                  </td>
                  <td className="text-right">{hull.eHull[i]!.toFixed(3)}</td>
                  <td className="w-20 text-right text-muted">
                    {hull.eHull[i]! > 0 ? "metastable" : "stable"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {hull.diagnostics.length > 0 && (
            <ul className="mt-1 text-[11px] text-warn">
              {hull.diagnostics.map((d, i) => (
                <li key={i}>
                  {d.kind === "duplicate-composition"
                    ? `${d.dropped} shares ${d.kept}'s composition (excluded)`
                    : d.message}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
