import { ELEMENTS, toCartesian, type Composition } from "../domain/composition";
import type { LowerHull } from "../thermodynamics/hull";
import { TETRA_EDGES, TETRA_VERTICES, tieLines } from "../visualization/geometry";

/** WebGL fallback: fixed orthographic SVG projection of the tetrahedron. */
export function Fallback2D({
  hull,
  samples,
  inspected,
  onPick,
}: {
  hull: LowerHull | null;
  samples: Composition[];
  inspected: Composition | null;
  onPick: (x: Composition) => void;
}) {
  const W = 520;
  const H = 440;
  const ax = -0.6;
  const proj = (p: readonly number[]) => {
    const [x, y, z] = toCartesian(p);
    const xr = x * Math.cos(ax) - y * Math.sin(ax);
    const yr = x * Math.sin(ax) + y * Math.cos(ax);
    return [60 + xr * 360 + 120, H - 60 - (z * 360 + yr * 110)] as const;
  };
  const V = TETRA_VERTICES.map((_, i) => proj([0, 1, 2, 3].map((e) => (e === i ? 1 : 0))));
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-full w-full"
      role="img"
      aria-label="2D projection of the phase diagram (WebGL unavailable)"
    >
      {TETRA_EDGES.map(([a, b]) => (
        <line
          key={`${a}${b}`}
          x1={V[a]![0]}
          y1={V[a]![1]}
          x2={V[b]![0]}
          y2={V[b]![1]}
          stroke="var(--fg)"
          strokeWidth={1}
        />
      ))}
      {hull &&
        tieLines(hull).map(([i, j]) => {
          const p = proj(hull.phases[i]!.composition);
          const q = proj(hull.phases[j]!.composition);
          return (
            <line
              key={`${i}-${j}`}
              x1={p[0]}
              y1={p[1]}
              x2={q[0]}
              y2={q[1]}
              stroke="var(--muted)"
              strokeOpacity={0.4}
            />
          );
        })}
      {hull?.stable.map((i) => {
        const ph = hull.phases[i]!;
        if (ph.counts.filter((c) => c > 0).length === 1) return null;
        const [x, y] = proj(ph.composition);
        return (
          <g key={ph.id}>
            <circle cx={x} cy={y} r={4} fill="var(--fg)" onClick={() => onPick(ph.composition)} />
            <text x={x + 6} y={y - 6} fontSize={11} fill="var(--fg)">
              {ph.formula}
            </text>
          </g>
        );
      })}
      {samples.map((s, i) => {
        const [x, y] = proj(s);
        return (
          <circle
            key={i}
            cx={x}
            cy={y}
            r={2.5}
            fill="#0072B2"
            fillOpacity={0.7}
            onClick={() => onPick(s)}
          />
        );
      })}
      {inspected &&
        (() => {
          const [x, y] = proj(inspected);
          return <circle cx={x} cy={y} r={6} fill="none" stroke="var(--fg)" strokeWidth={2} />;
        })()}
      {ELEMENTS.map((el, i) => (
        <text
          key={el}
          x={V[i]![0] + 6}
          y={V[i]![1] + 4}
          fontSize={13}
          fontWeight={600}
          fill="var(--fg)"
        >
          {el}
        </text>
      ))}
    </svg>
  );
}
