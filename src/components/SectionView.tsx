import { useEffect, useMemo, useRef, useState, type Dispatch } from "react";
import { formatComposition } from "../domain/composition";
import { sequentialCss } from "../app/colors";
import { fmt } from "../app/download";
import type { Action } from "../app/state";
import { thermalObjective, type TruthModel } from "../property/objective";
import {
  InvariantJob,
  parseEndMember,
  regionAnchors,
  sectionCell,
  SectionJob,
  type EndMember,
  type InvariantReaction,
  type SectionGrid,
  type SectionSpec,
} from "../thermodynamics/section";
import { T_REF } from "../thermodynamics/thermal";

interface Props {
  model: TruthModel | null;
  dispatch: Dispatch<Action>;
}

type Mode = "binary" | "ternary";
type ColorMode = "phases" | "objective";

const MARGIN = { left: 56, right: 16, top: 14, bottom: 42 };
const QUALITY = {
  draft: { nx: 80, nt: 50, n: 60 },
  fine: { nx: 160, nt: 100, n: 120 },
} as const;

/** Plot geometry: maps CSS pixels to grid cells (and back) for either section kind. */
interface Geometry {
  readonly width: number;
  readonly height: number;
  /** Grid cell under a CSS pixel, -1 outside the plot. */
  cellAt(px: number, py: number): number;
  /** CSS pixel of a grid cell's centre. */
  centre(i: number, j: number): [number, number];
  /** T–x sections: CSS pixel segment [x0, x1] at y of an invariant line. */
  invariant?(r: InvariantReaction): { x0: number; x1: number; y: number };
}

function geometry(grid: SectionGrid, width: number): Geometry {
  const spec = grid.spec;
  if (spec.kind === "binary") {
    const height = Math.round(Math.min(460, Math.max(260, width * 0.58)));
    const w = width - MARGIN.left - MARGIN.right;
    const h = height - MARGIN.top - MARGIN.bottom;
    return {
      width,
      height,
      cellAt(px, py) {
        const u = (px - MARGIN.left) / w;
        const v = 1 - (py - MARGIN.top) / h;
        if (u < 0 || u > 1 || v < 0 || v > 1) return -1;
        const i = Math.round(u * (grid.width - 1));
        const j = Math.round(v * (grid.height - 1));
        return j * grid.width + i;
      },
      centre: (i, j) => [
        MARGIN.left + (w * i) / Math.max(1, grid.width - 1),
        MARGIN.top + h * (1 - j / Math.max(1, grid.height - 1)),
      ],
      invariant(r) {
        // The line reaches half a column beyond the outermost columns found.
        const dx = w / Math.max(1, grid.width - 1);
        const at = (i: number) => MARGIN.left + (w * i) / Math.max(1, grid.width - 1);
        return {
          x0: Math.max(MARGIN.left, at(r.i0) - dx / 2),
          x1: Math.min(MARGIN.left + w, at(r.i1) + dx / 2),
          y: MARGIN.top + h * (1 - (r.t - spec.tMin) / (spec.tMax - spec.tMin)),
        };
      },
    };
  }
  const side = Math.min(width - 80, 560);
  const triH = (side * Math.sqrt(3)) / 2;
  const height = Math.round(triH + 56);
  const ax = (width - side) / 2;
  const ay = triH + 24;
  const n = spec.n;
  return {
    width,
    height,
    cellAt(px, py) {
      // Barycentric (A bottom-left, B bottom-right, C top).
      const wc = (ay - py) / triH;
      const wb = (px - ax) / side - wc / 2;
      const wa = 1 - wb - wc;
      if (wa < -1e-9 || wb < -1e-9 || wc < -1e-9) return -1;
      let i = Math.round(wb * n);
      let j = Math.round(wc * n);
      if (i + j > n) {
        if (wb * n - i > wc * n - j) j = n - i;
        else i = n - j;
      }
      return j * grid.width + i;
    },
    centre: (i, j) => [ax + (side * i) / n + (side * j) / (2 * n), ay - (triH * j) / n],
  };
}

function cssVar(name: string, fallback: string): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function hexRgb(c: string): [number, number, number] {
  const m = /^#?([0-9a-f]{6})$/i.exec(c);
  if (m) {
    const v = parseInt(m[1]!, 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  const r = /rgba?\(([^)]+)\)/.exec(c);
  if (r) {
    const [a, b, d] = r[1]!.split(",").map((s) => Number(s.trim()));
    return [a ?? 0, b ?? 0, d ?? 0];
  }
  return [128, 128, 128];
}

function regionFill(liquids: number, liquidOnly: boolean): string {
  if (liquids === 0) return cssVar("--phase-solid", "#f4f4f4");
  if (liquidOnly) return cssVar(liquids > 1 ? "--phase-liquid2" : "--phase-liquid", "#a8c8e8");
  return cssVar("--phase-mixed", "#d9e7f5");
}

/** Raster the section into an offscreen canvas at CSS resolution; returns the per-pixel cell map. */
function rasterise(
  grid: SectionGrid,
  geo: Geometry,
  colorMode: ColorMode,
): { canvas: HTMLCanvasElement; cells: Int32Array } {
  const { width, height } = geo;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(width, height);
  const cells = new Int32Array(width * height).fill(-1);
  for (let py = 0; py < height; py++)
    for (let px = 0; px < width; px++) cells[py * width + px] = geo.cellAt(px + 0.5, py + 0.5);

  const regionRgb = grid.names.map((name, r) =>
    hexRgb(regionFill(grid.liquids[r]!, !name.includes("+"))),
  );
  let lo = Infinity;
  let hi = -Infinity;
  for (let c = 0; c < grid.value.length; c++) {
    const v = grid.value[c]!;
    if (grid.region[c]! >= 0 && Number.isFinite(v)) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  }
  const pending = hexRgb(cssVar("--surface-2", "#f2f2f2"));
  const line = hexRgb(cssVar("--fg", "#0a0a0a"));
  const regionAt = (k: number) => (cells[k]! < 0 ? -2 : grid.region[cells[k]!]!);
  for (let py = 0; py < height; py++)
    for (let px = 0; px < width; px++) {
      const k = py * width + px;
      const c = cells[k]!;
      if (c < 0) continue;
      const r = grid.region[c]!;
      let rgb: readonly number[];
      if (r < 0) rgb = pending;
      else if (colorMode === "objective" && Number.isFinite(grid.value[c]!)) {
        rgb = hexRgb(sequentialCss(hi > lo ? (grid.value[c]! - lo) / (hi - lo) : 0.5));
      } else rgb = regionRgb[r]!;
      // Phase boundaries: the region changes towards the right / lower pixel.
      const boundary =
        r >= 0 &&
        ((px + 1 < width && regionAt(k + 1) >= 0 && regionAt(k + 1) !== r) ||
          (py + 1 < height && regionAt(k + width) >= 0 && regionAt(k + width) !== r));
      const o = 4 * k;
      const a = boundary ? 0.75 : 0;
      img.data[o] = rgb[0]! * (1 - a) + line[0] * a;
      img.data[o + 1] = rgb[1]! * (1 - a) + line[1] * a;
      img.data[o + 2] = rgb[2]! * (1 - a) + line[2] * a;
      img.data[o + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
  return { canvas, cells };
}

function niceStep(range: number, target: number): number {
  const raw = range / target;
  const p = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

function draw(
  canvas: HTMLCanvasElement,
  grid: SectionGrid,
  geo: Geometry,
  colorMode: ColorMode,
  invariants: readonly InvariantReaction[],
): void {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(geo.width * dpr);
  canvas.height = Math.round(geo.height * dpr);
  canvas.style.width = `${geo.width}px`;
  canvas.style.height = `${geo.height}px`;
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, geo.width, geo.height);
  const raster = rasterise(grid, geo, colorMode);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(raster.canvas, 0, 0, geo.width, geo.height);

  const fg = cssVar("--fg", "#0a0a0a");
  const muted = cssVar("--muted", "#666");
  const bg = cssVar("--bg", "#fff");
  ctx.font = "11px Geist Variable, system-ui, sans-serif";
  ctx.fillStyle = muted;
  ctx.strokeStyle = muted;
  ctx.lineWidth = 1;
  const spec = grid.spec;
  if (spec.kind === "binary") {
    const w = geo.width - MARGIN.left - MARGIN.right;
    const h = geo.height - MARGIN.top - MARGIN.bottom;
    ctx.strokeRect(MARGIN.left + 0.5, MARGIN.top + 0.5, w, h);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let k = 0; k <= 5; k++) {
      const x = MARGIN.left + (w * k) / 5;
      ctx.fillText((k / 5).toFixed(1), x, MARGIN.top + h + 6);
    }
    ctx.fillStyle = fg;
    ctx.textAlign = "left";
    ctx.fillText(spec.members[0].label, MARGIN.left, MARGIN.top + h + 22);
    ctx.textAlign = "right";
    ctx.fillText(spec.members[1].label, MARGIN.left + w, MARGIN.top + h + 22);
    ctx.textAlign = "center";
    ctx.fillStyle = muted;
    ctx.fillText(`x  in  (1−x)·A + x·B`, MARGIN.left + w / 2, MARGIN.top + h + 22);
    const step = niceStep(spec.tMax - spec.tMin, 6);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let t = Math.ceil(spec.tMin / step) * step; t <= spec.tMax + 1e-9; t += step) {
      const y = MARGIN.top + h * (1 - (t - spec.tMin) / (spec.tMax - spec.tMin));
      ctx.fillText(String(Math.round(t)), MARGIN.left - 6, y);
    }
    ctx.save();
    ctx.translate(14, MARGIN.top + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("T (K)", 0, 0);
    ctx.restore();
  } else {
    const n = spec.n;
    const corners = [geo.centre(0, 0), geo.centre(n, 0), geo.centre(0, n)];
    ctx.beginPath();
    corners.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.stroke();
    ctx.fillStyle = fg;
    ctx.font = "600 12px Geist Variable, system-ui, sans-serif";
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    ctx.fillText(spec.members[0].label, corners[0]![0], corners[0]![1] + 6);
    ctx.fillText(spec.members[1].label, corners[1]![0], corners[1]![1] + 6);
    ctx.textBaseline = "bottom";
    ctx.fillText(spec.members[2].label, corners[2]![0], corners[2]![1] - 6);
  }

  // Region labels: the name where it fits, else its number in the region table.
  if (grid.computed === grid.total) {
    ctx.font = "11px Geist Variable, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const anchors = regionAnchors(grid).sort((a, b) => b.cells - a.cells);
    for (const a of anchors) {
      const [x, y] = geo.centre(a.i, a.j);
      // Horizontal run of this region through the anchor (CSS pixels).
      const py = Math.round(y);
      let l = Math.round(x);
      let r = l;
      const at = (px: number) => {
        const c = raster.cells[py * geo.width + px];
        return c !== undefined && c >= 0 && grid.region[c] === a.id;
      };
      while (l > 0 && at(l - 1)) l--;
      while (r < geo.width - 1 && at(r + 1)) r++;
      const run = r - l;
      const name = grid.names[a.id]!;
      const tw = ctx.measureText(name).width;
      const cx = (l + r) / 2;
      let text: string;
      if (tw + 8 < run) text = name;
      else if (run >= 12) text = String(a.id + 1);
      else continue;
      const w = ctx.measureText(text).width + 6;
      ctx.fillStyle = bg;
      ctx.globalAlpha = 0.8;
      ctx.fillRect(cx - w / 2, py - 7, w, 14);
      ctx.globalAlpha = 1;
      ctx.fillStyle = fg;
      ctx.fillText(text, cx, py);
    }
  }

  // Invariant reactions: dashed horizontal lines, tagged I1, I2, … (table below).
  // Tags sit just below the right end of the line (above it are the
  // liquid-bearing regions, whose labels crowd the line).
  if (geo.invariant) {
    ctx.font = "600 10px Geist Variable, system-ui, sans-serif";
    ctx.textBaseline = "top";
    invariants.forEach((r, k) => {
      const { x0, x1, y } = geo.invariant!(r);
      ctx.strokeStyle = fg;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.stroke();
      ctx.setLineDash([]);
      const tag = `I${k + 1} ${Math.round(r.t)} K`;
      const tw = ctx.measureText(tag).width + 6;
      const tx = Math.min(x1 - tw, geo.width - MARGIN.right - tw);
      ctx.fillStyle = bg;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(tx, y + 2, tw, 12);
      ctx.globalAlpha = 1;
      ctx.fillStyle = fg;
      ctx.textAlign = "left";
      ctx.fillText(tag, tx + 3, y + 3);
    });
  }
}

function useWidth(ref: React.RefObject<HTMLElement | null>): number {
  const [w, setW] = useState(640);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver((e) => setW(Math.max(320, Math.floor(e[0]!.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return w;
}

function parseAll(texts: readonly string[]): { members: EndMember[] | null; error: string | null } {
  try {
    const members = texts.map(parseEndMember);
    const keys = new Set(
      members.map((m) =>
        formatComposition(m.counts.map((v, _, a) => v / a.reduce((s, q) => s + q, 0))),
      ),
    );
    if (keys.size !== members.length) return { members: null, error: "End members must differ." };
    return { members, error: null };
  } catch (e) {
    return { members: null, error: (e as Error).message };
  }
}

export function SectionView({ model, dispatch }: Props) {
  const system = model?.thermal ?? null;
  const [mode, setMode] = useState<Mode>("binary");
  const [colorMode, setColorMode] = useState<ColorMode>("phases");
  const [quality, setQuality] = useState<keyof typeof QUALITY>("draft");
  const [binary, setBinary] = useState({ a: "Li3PS4", b: "Li4GeS4", tMin: 300, tMax: 1500 });
  const [ternary, setTernary] = useState({ a: "Li2S", b: "P2S5", c: "GeS2", t: 900 });
  const [grid, setGrid] = useState<SectionGrid | null>(null);
  // Invariant reactions of the current T–x grid (null while being searched).
  const [invariants, setInvariants] = useState<InvariantReaction[] | null>(null);
  const [tick, setTick] = useState(0);
  const [hover, setHover] = useState<{
    x: number;
    y: number;
    cell: number;
    invariant: number;
  } | null>(null);
  const host = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const width = useWidth(host);

  const parsed = useMemo(
    () => parseAll(mode === "binary" ? [binary.a, binary.b] : [ternary.a, ternary.b, ternary.c]),
    [mode, binary.a, binary.b, ternary.a, ternary.b, ternary.c],
  );
  const tError =
    mode === "binary"
      ? !(binary.tMin >= 100 && binary.tMax <= 3000 && binary.tMax - binary.tMin >= 50)
        ? "Temperature range: 100–3000 K, at least 50 K wide."
        : null
      : !(ternary.t >= 100 && ternary.t <= 3000)
        ? "Temperature: 100–3000 K."
        : null;
  const error = parsed.error ?? tError;

  const spec = useMemo((): SectionSpec | null => {
    if (!parsed.members || tError) return null;
    const q = QUALITY[quality];
    return mode === "binary"
      ? {
          kind: "binary",
          members: [parsed.members[0]!, parsed.members[1]!],
          tMin: binary.tMin,
          tMax: binary.tMax,
          nx: q.nx,
          nt: q.nt,
        }
      : {
          kind: "ternary",
          members: [parsed.members[0]!, parsed.members[1]!, parsed.members[2]!],
          temperature: ternary.t,
          n: q.n,
        };
  }, [parsed, tError, quality, mode, binary.tMin, binary.tMax, ternary.t]);
  const specKey = spec ? JSON.stringify(spec) : null;

  // Progressive computation, debounced on input changes.
  useEffect(() => {
    if (!system || !model || !spec) return;
    let raf = 0;
    let last = 0;
    const timer = setTimeout(() => {
      const job = new SectionJob(
        system,
        spec,
        (eq) => thermalObjective(model.scenario, system.phases, eq).value,
      );
      setGrid(job.grid);
      setInvariants(null);
      let inv: InvariantJob | null = null;
      const loop = (now: number) => {
        let done = job.step(12);
        if (done) {
          // Then the invariant reactions (T–x sections only).
          inv ??= new InvariantJob(system, job.grid);
          done = inv.step(12);
          if (done) setInvariants(inv.invariants.slice().sort((a, b) => a.t - b.t));
        }
        if (done || now - last > 120) {
          last = now;
          setTick((t) => t + 1);
        }
        if (!done) raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    }, 250);
    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(raf);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [specKey, system, model]);

  const geo = useMemo(() => (grid ? geometry(grid, width) : null), [grid, width]);
  useEffect(() => {
    if (!grid || !geo || !canvasRef.current) return;
    draw(canvasRef.current, grid, geo, colorMode, invariants ?? []);
  }, [grid, geo, colorMode, tick, invariants]);

  if (!system || !model)
    return (
      <p className="py-6 text-center text-[12px] text-muted">
        This scenario has no phase model (smooth control): no sections.
      </p>
    );

  const done = grid ? grid.computed === grid.total : false;
  const searching = done && grid?.spec.kind === "binary" && invariants === null;
  const hoverInvariant =
    hover && invariants && hover.invariant >= 0 ? invariants[hover.invariant]! : null;
  const hoverInfo =
    hover && grid && hover.cell >= 0 && grid.region[hover.cell]! >= 0
      ? (() => {
          const i = hover.cell % grid.width;
          const j = Math.floor(hover.cell / grid.width);
          const cell = sectionCell(grid.spec, i, j)!;
          return {
            ...cell,
            name: grid.names[grid.region[hover.cell]!]!,
            liquid: grid.liquid[hover.cell]!,
            value: grid.value[hover.cell]!,
          };
        })()
      : null;
  const phaseOptions = system.phases.map((p) => p.formula);
  const counts = grid
    ? grid.names.map((_, r) => {
        let k = 0;
        for (let c = 0; c < grid.region.length; c++) if (grid.region[c] === r) k++;
        return k;
      })
    : [];
  let vLo = Infinity;
  let vHi = -Infinity;
  if (grid)
    for (let c = 0; c < grid.value.length; c++)
      if (grid.region[c]! >= 0 && Number.isFinite(grid.value[c]!)) {
        vLo = Math.min(vLo, grid.value[c]!);
        vHi = Math.max(vHi, grid.value[c]!);
      }

  const endInput = (label: string, value: string, set: (v: string) => void) => (
    <label className="flex flex-col gap-0.5">
      <span className="label">{label}</span>
      <input
        type="text"
        className="w-28"
        list="section-phases"
        value={value}
        spellCheck={false}
        aria-label={`End member ${label}`}
        onChange={(e) => set(e.target.value)}
      />
    </label>
  );
  const numInput = (label: string, value: number, set: (v: number) => void) => (
    <label className="flex flex-col gap-0.5">
      <span className="label">{label}</span>
      <input
        type="number"
        className="w-24"
        step={50}
        value={value}
        aria-label={label}
        onChange={(e) => set(Number(e.target.value))}
      />
    </label>
  );

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-end gap-3">
        <div
          className="flex rounded-md border border-border-strong p-0.5 text-[12px]"
          role="group"
          aria-label="Section type"
        >
          {(
            [
              ["binary", "Pseudo-binary T–x"],
              ["ternary", "Pseudo-ternary (isothermal)"],
            ] as const
          ).map(([m, label]) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              className={`rounded px-2 py-0.5 ${mode === m ? "bg-surface-2 text-foreground" : "text-muted"}`}
              onClick={() => setMode(m)}
            >
              {label}
            </button>
          ))}
        </div>
        <datalist id="section-phases">
          {phaseOptions.map((f) => (
            <option key={f} value={f} />
          ))}
        </datalist>
        {mode === "binary" ? (
          <>
            {endInput("A", binary.a, (a) => setBinary((s) => ({ ...s, a })))}
            {endInput("B", binary.b, (b) => setBinary((s) => ({ ...s, b })))}
            {numInput("T min (K)", binary.tMin, (tMin) => setBinary((s) => ({ ...s, tMin })))}
            {numInput("T max (K)", binary.tMax, (tMax) => setBinary((s) => ({ ...s, tMax })))}
          </>
        ) : (
          <>
            {endInput("A", ternary.a, (a) => setTernary((s) => ({ ...s, a })))}
            {endInput("B", ternary.b, (b) => setTernary((s) => ({ ...s, b })))}
            {endInput("C", ternary.c, (c) => setTernary((s) => ({ ...s, c })))}
            {numInput("T (K)", ternary.t, (t) => setTernary((s) => ({ ...s, t })))}
          </>
        )}
        <label className="flex flex-col gap-0.5">
          <span className="label">Resolution</span>
          <select
            value={quality}
            onChange={(e) => setQuality(e.target.value as keyof typeof QUALITY)}
            aria-label="Section resolution"
          >
            <option value="draft">Draft</option>
            <option value="fine">Fine</option>
          </select>
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="label">Colour</span>
          <select
            value={colorMode}
            onChange={(e) => setColorMode(e.target.value as ColorMode)}
            aria-label="Section colouring"
          >
            <option value="phases">Phase regions</option>
            <option value="objective">Objective (quenched)</option>
          </select>
        </label>
      </div>
      {error && <p className="text-[12px] text-danger">{error}</p>}
      <div ref={host} className="relative w-full">
        {grid && (
          <canvas
            ref={canvasRef}
            role="img"
            aria-label={
              grid.spec.kind === "binary"
                ? `Temperature–composition section ${grid.spec.members[0].label}–${grid.spec.members[1].label}`
                : `Isothermal section ${grid.spec.members.map((m) => m.label).join("–")} at ${grid.spec.temperature} K`
            }
            className="block cursor-crosshair"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const x = e.clientX - rect.left;
              const y = e.clientY - rect.top;
              const cell = geo ? geo.cellAt(x, y) : -1;
              const invariant =
                geo?.invariant && invariants
                  ? invariants.findIndex((r) => {
                      const s = geo.invariant!(r);
                      return x >= s.x0 && x <= s.x1 && Math.abs(y - s.y) <= 4;
                    })
                  : -1;
              setHover({ x, y, cell, invariant });
            }}
            onMouseLeave={() => setHover(null)}
            onClick={() => {
              if (!hoverInfo) return;
              dispatch({
                type: "inspect",
                composition: hoverInfo.x,
                point: null,
                temperature: Math.round(hoverInfo.t),
              });
            }}
          />
        )}
        {hover && hoverInvariant && (
          <div
            className="pointer-events-none absolute z-10 rounded-md border border-border-strong bg-background px-2 py-1 text-[11px] tabular-nums shadow-sm"
            style={{ left: Math.min(hover.x + 12, width - 260), top: hover.y + 12, maxWidth: 260 }}
          >
            <div className="font-medium text-foreground">
              I{hover.invariant + 1} · invariant at {hoverInvariant.t.toFixed(1)} K
            </div>
            <div className="text-muted">{hoverInvariant.reaction}</div>
            <div className="text-subtle">on heating (left → right)</div>
          </div>
        )}
        {hover && hoverInfo && !hoverInvariant && (
          <div
            className="pointer-events-none absolute z-10 rounded-md border border-border-strong bg-background px-2 py-1 text-[11px] tabular-nums shadow-sm"
            style={{
              left: Math.min(hover.x + 12, width - 220),
              top: hover.y + 12,
              maxWidth: 220,
            }}
          >
            <div className="font-medium text-foreground">{hoverInfo.name}</div>
            <div className="text-muted">
              {grid!.spec.kind === "binary"
                ? `x = ${hoverInfo.w[1]!.toFixed(3)}`
                : `A:B:C = ${hoverInfo.w.map((v) => v.toFixed(2)).join(" : ")}`}{" "}
              · {Math.round(hoverInfo.t)} K
            </div>
            <div className="text-muted">{formatComposition(hoverInfo.x)}</div>
            {hoverInfo.liquid > 0 && (
              <div className="text-muted">liquid {(hoverInfo.liquid * 100).toFixed(0)} at.%</div>
            )}
            <div className="text-muted">f (quenched) {fmt(hoverInfo.value, 3)}</div>
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted">
        {colorMode === "phases" ? (
          <>
            {(
              [
                ["--phase-solid", "solids only"],
                ["--phase-mixed", "solid + liquid"],
                ["--phase-liquid", "liquid"],
              ] as const
            ).map(([v, label]) => (
              <span key={v} className="flex items-center gap-1.5">
                <span
                  className="inline-block h-3 w-3 rounded-sm border border-border-strong"
                  style={{ background: `var(${v})` }}
                />
                {label}
              </span>
            ))}
            <span>lines: phase boundaries</span>
            {grid?.spec.kind === "binary" && <span>dashed: invariant reactions</span>}
          </>
        ) : (
          Number.isFinite(vLo) && (
            <span className="flex items-center gap-1.5">
              {fmt(vLo, 2)}
              <span
                className="inline-block h-3 w-32 rounded-sm"
                style={{
                  background: `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map(sequentialCss).join(",")})`,
                }}
              />
              {fmt(vHi, 2)} log₁₀ S/cm (quenched assemblage)
            </span>
          )
        )}
        <span className="ml-auto tabular-nums">
          {grid
            ? done
              ? searching
                ? `${grid.total.toLocaleString()} equilibria · finding invariant reactions…`
                : `${grid.total.toLocaleString()} equilibria`
              : `computing ${Math.round((100 * grid.computed) / grid.total)}%`
            : "…"}
        </span>
      </div>
      {grid && invariants && invariants.length > 0 && (
        <div className="text-[12px]">
          <table className="w-full tabular-nums" aria-label="Invariant reactions">
            <caption className="mb-1 text-left text-muted">
              Invariant reactions (phases react at a fixed temperature; read on heating)
            </caption>
            <thead className="text-muted">
              <tr>
                <th className="w-8 text-left font-normal">#</th>
                <th className="w-20 text-right font-normal">T (K)</th>
                <th className="pl-4 text-left font-normal">Reaction</th>
                <th className="text-right font-normal">x range</th>
              </tr>
            </thead>
            <tbody>
              {invariants.map((r, k) => {
                const n = Math.max(1, grid.width - 1);
                return (
                  <tr key={`${r.t}-${r.reaction}`} className="border-t border-border">
                    <td className="text-muted">I{k + 1}</td>
                    <td className="text-right">{r.t.toFixed(1)}</td>
                    <td className="pl-4">{r.reaction}</td>
                    <td className="text-right text-muted">
                      {(r.i0 / n).toFixed(2)}–{(r.i1 / n).toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {grid && done && (
        <details className="text-[12px]">
          <summary className="cursor-pointer text-muted">
            Regions ({grid.names.length}) — table view
          </summary>
          <table className="mt-1 w-full tabular-nums">
            <thead className="text-muted">
              <tr>
                <th className="w-8 text-left font-normal">#</th>
                <th className="text-left font-normal">Assemblage</th>
                <th className="text-right font-normal">share of section</th>
              </tr>
            </thead>
            <tbody>
              {grid.names.map((name, r) => (
                <tr key={name} className="border-t border-border">
                  <td className="text-muted">{r + 1}</td>
                  <td>{name}</td>
                  <td className="text-right">{((100 * counts[r]!) / grid.total).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <p className="text-[11px] text-subtle">
        {mode === "binary"
          ? "Pseudo-binary join: compositions (1−x)·A + x·B in formula units; off-join phases appear where the join is not a true binary."
          : "Isothermal section of the plane through A, B and C (formula-unit fractions)."}{" "}
        Equilibria from the temperature-dependent model (solids with entropy + ionic-melt liquid
        {model.scenario.thermal
          ? ""
          : `; this scenario's oracle stays the solid hull at ${T_REF} K`}
        ). Hover for details; click to inspect. Synthetic data.
      </p>
    </div>
  );
}
