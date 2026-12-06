import { forwardRef, useMemo } from "react";
import type { RunResult } from "../benchmark/runner";
import { regretTrace, traceBands } from "../benchmark/statistics";
import { ALGORITHM_STYLE } from "../app/colors";
import { OPTIMIZERS } from "../optimizers/registry";
import type { OptimizerId } from "../optimizers/types";

interface Props {
  groups: ReadonlyMap<OptimizerId, readonly RunResult[]>;
  fStar: number | null;
  mode: "regret" | "best";
  epsilon: number;
  initialCount: number;
  /** False when runs use different instances (their f* differ): hide the f* line. */
  sharedReference?: boolean;
}

const W = 860;
const H = 300;
const M = { l: 56, r: 16, t: 14, b: 36 };
const FLOOR = 1e-3;

export const ConvergenceChart = forwardRef<SVGSVGElement, Props>(function ConvergenceChart(
  { groups, fStar, mode, epsilon, initialCount, sharedReference = true },
  ref,
) {
  const series = useMemo(() => {
    if (fStar === null) return [];
    const out: {
      id: OptimizerId;
      median: Float64Array;
      q1: Float64Array;
      q3: Float64Array;
      n: number;
    }[] = [];
    for (const [id, runs] of groups) {
      if (!runs.length) continue;
      const len = Math.min(...runs.map((r) => r.bestTrue.length));
      const traces = runs.map((r) =>
        mode === "regret" ? regretTrace(r.bestTrue, r.fStar ?? fStar) : r.bestTrue,
      );
      const b = traceBands(traces, len);
      out.push({ id, ...b, n: runs.length });
    }
    return out;
  }, [groups, fStar, mode]);

  const B = Math.max(1, ...series.map((s) => s.median.length));
  let yMin: number;
  let yMax: number;
  if (mode === "regret") {
    let mx = FLOOR * 10;
    for (const s of series) for (let i = 0; i < s.q3.length; i++) mx = Math.max(mx, s.q3[i]!);
    yMin = Math.log10(FLOOR);
    yMax = Math.ceil(Math.log10(mx) * 2) / 2;
  } else {
    let mn = Infinity;
    for (const s of series) for (let i = 0; i < s.q1.length; i++) mn = Math.min(mn, s.q1[i]!);
    yMax = (fStar ?? 0) + 0.1;
    yMin = Number.isFinite(mn) ? Math.floor(mn * 2) / 2 : yMax - 5;
  }
  const xs = (i: number) => M.l + ((i + 1 - 1) / Math.max(1, B - 1)) * (W - M.l - M.r);
  const yv = (v: number) => {
    const t = mode === "regret" ? Math.log10(Math.max(FLOOR, v)) : v;
    return M.t + (1 - (t - yMin) / (yMax - yMin || 1)) * (H - M.t - M.b);
  };
  const path = (arr: Float64Array) => {
    let d = "";
    for (let i = 0; i < arr.length; i++)
      d += `${i ? "L" : "M"}${xs(i).toFixed(1)},${yv(arr[i]!).toFixed(1)}`;
    return d;
  };
  const band = (lo: Float64Array, hi: Float64Array) => {
    let d = "";
    for (let i = 0; i < hi.length; i++)
      d += `${i ? "L" : "M"}${xs(i).toFixed(1)},${yv(hi[i]!).toFixed(1)}`;
    for (let i = lo.length - 1; i >= 0; i--) d += `L${xs(i).toFixed(1)},${yv(lo[i]!).toFixed(1)}`;
    return d + "Z";
  };
  const xticks = [1, 16, 32, 64, 128, 256, 512, 1024].filter((t) => t <= B);
  const yticks: { v: number; label: string }[] = [];
  if (mode === "regret") {
    for (let e = Math.ceil(yMin); e <= yMax; e++)
      yticks.push({ v: 10 ** e, label: e === -3 ? "≤10⁻³" : `10${superscript(e)}` });
  } else {
    for (let v = Math.ceil(yMin); v <= yMax; v += 0.5) yticks.push({ v, label: v.toFixed(1) });
  }

  return (
    <figure className="flex flex-col gap-1">
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label={
          mode === "regret"
            ? "Simple regret versus evaluations, median and IQR per algorithm"
            : "Best true value versus evaluations"
        }
        xmlns="http://www.w3.org/2000/svg"
        fontFamily="Geist Variable, system-ui, sans-serif"
      >
        <rect x={0} y={0} width={W} height={H} fill="var(--bg)" />
        {yticks.map((t) => (
          <g key={t.label}>
            <line x1={M.l} x2={W - M.r} y1={yv(t.v)} y2={yv(t.v)} stroke="var(--plot-grid)" />
            <text x={M.l - 6} y={yv(t.v) + 4} textAnchor="end" fontSize={11} fill="var(--muted)">
              {t.label}
            </text>
          </g>
        ))}
        {xticks.map((t) => (
          <g key={t}>
            <line
              x1={xs(t - 1)}
              x2={xs(t - 1)}
              y1={H - M.b}
              y2={H - M.b + 4}
              stroke="var(--muted)"
            />
            <text
              x={xs(t - 1)}
              y={H - M.b + 16}
              textAnchor="middle"
              fontSize={11}
              fill="var(--muted)"
            >
              {t}
            </text>
          </g>
        ))}
        <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} stroke="var(--border-strong)" />
        {initialCount > 0 && initialCount < B && (
          <g>
            <line
              x1={xs(initialCount - 1)}
              x2={xs(initialCount - 1)}
              y1={M.t}
              y2={H - M.b}
              stroke="var(--border-strong)"
              strokeDasharray="2 3"
            />
            <text x={xs(initialCount - 1) + 4} y={M.t + 10} fontSize={10} fill="var(--subtle)">
              initial design
            </text>
          </g>
        )}
        {mode === "regret" && epsilon > FLOOR && (
          <g>
            <line
              x1={M.l}
              x2={W - M.r}
              y1={yv(epsilon)}
              y2={yv(epsilon)}
              stroke="var(--ok)"
              strokeDasharray="4 4"
            />
            <text
              x={W - M.r - 4}
              y={yv(epsilon) - 4}
              textAnchor="end"
              fontSize={10}
              fill="var(--ok)"
            >
              success ε = {epsilon}
            </text>
          </g>
        )}
        {mode === "best" && fStar !== null && sharedReference && (
          <g>
            <line
              x1={M.l}
              x2={W - M.r}
              y1={yv(fStar)}
              y2={yv(fStar)}
              stroke="var(--danger)"
              strokeDasharray="4 4"
            />
            <text
              x={W - M.r - 4}
              y={yv(fStar) - 4}
              textAnchor="end"
              fontSize={10}
              fill="var(--danger)"
            >
              exact reference f* = {fStar.toFixed(3)}
            </text>
          </g>
        )}
        {series.map((s) => (
          <path
            key={`${s.id}-band`}
            d={band(s.q1, s.q3)}
            fill={ALGORITHM_STYLE[s.id].color}
            fillOpacity={0.12}
            stroke="none"
          />
        ))}
        {series.map((s) => (
          <path
            key={s.id}
            d={path(s.median)}
            fill="none"
            stroke={ALGORITHM_STYLE[s.id].color}
            strokeWidth={2}
            strokeDasharray={ALGORITHM_STYLE[s.id].dash}
          />
        ))}
        <text x={(W + M.l) / 2} y={H - 4} textAnchor="middle" fontSize={11} fill="var(--muted)">
          oracle evaluations (incl. shared initial design)
        </text>
        <text
          x={12}
          y={(H - M.b) / 2}
          fontSize={11}
          fill="var(--muted)"
          transform={`rotate(-90 12 ${(H - M.b) / 2})`}
          textAnchor="middle"
        >
          {mode === "regret" ? "simple regret (log₁₀ S/cm)" : "best true f (log₁₀ S/cm)"}
        </text>
      </svg>
      <figcaption className="flex flex-wrap gap-x-4 gap-y-1 px-1 text-[12px]">
        {series.map((s) => (
          <span key={s.id} className="flex items-center gap-1.5">
            <svg width="22" height="10" aria-hidden="true">
              <line
                x1="1"
                y1="5"
                x2="21"
                y2="5"
                stroke={ALGORITHM_STYLE[s.id].color}
                strokeWidth="2.5"
                strokeDasharray={ALGORITHM_STYLE[s.id].dash}
              />
            </svg>
            {OPTIMIZERS.find((o) => o.id === s.id)?.label}{" "}
            <span className="text-subtle">n={s.n}</span>
          </span>
        ))}
        {series.length > 0 && (
          <span className="text-subtle">line = median, band = IQR across run seeds</span>
        )}
      </figcaption>
    </figure>
  );
});

function superscript(n: number): string {
  const map: Record<string, string> = {
    "-": "⁻",
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
  };
  return String(n)
    .split("")
    .map((c) => map[c] ?? c)
    .join("");
}
