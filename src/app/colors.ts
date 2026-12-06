import type { OptimizerId } from "../optimizers/types";

/**
 * Okabe–Ito colour-blind-safe palette, always paired with a dash pattern and a
 * marker so that colour is never the only channel.
 */
export const ALGORITHM_STYLE: Readonly<
  Record<OptimizerId, { color: string; dash: string; marker: string }>
> = {
  sa: { color: "#E69F00", dash: "", marker: "circle" },
  bo: { color: "#0072B2", dash: "6 3", marker: "square" },
  random: { color: "#8C8C8C", dash: "2 3", marker: "triangle" },
  sobol: { color: "#56B4E9", dash: "8 3 2 3", marker: "diamond" },
  greedy: { color: "#009E73", dash: "4 2", marker: "cross" },
  de: { color: "#CC79A7", dash: "10 4", marker: "plus" },
  ga: { color: "#D55E00", dash: "1 2", marker: "star" },
  pso: { color: "#F0E442", dash: "3 6", marker: "circle" },
  cmaes: { color: "#882255", dash: "12 2", marker: "square" },
  pt: { color: "#A6611A", dash: "5 2 1 2", marker: "triangle" },
  direct: { color: "#7570B3", dash: "2 2", marker: "diamond" },
  mcts: { color: "#66A61E", dash: "9 2 2 2", marker: "cross" },
};

/** Viridis-like sequential map (perceptually ordered), t in [0, 1]. */
const VIRIDIS = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 74, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [109, 205, 89],
  [180, 222, 44],
  [253, 231, 37],
];

export function sequential(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x));
  const f = x - i;
  const a = VIRIDIS[i]!;
  const b = VIRIDIS[i + 1]!;
  return [
    (a[0]! + f * (b[0]! - a[0]!)) / 255,
    (a[1]! + f * (b[1]! - a[1]!)) / 255,
    (a[2]! + f * (b[2]! - a[2]!)) / 255,
  ];
}

export function sequentialCss(t: number): string {
  const [r, g, b] = sequential(t);
  return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

/** Qualitative palette for coexistence regions (Tol muted). */
export const REGION_PALETTE = [
  "#332288",
  "#88CCEE",
  "#44AA99",
  "#117733",
  "#999933",
  "#DDCC77",
  "#CC6677",
  "#882255",
  "#AA4499",
  "#6699CC",
  "#DDDDDD",
  "#661100",
];
