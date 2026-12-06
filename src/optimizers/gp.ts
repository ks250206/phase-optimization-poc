/**
 * Minimal Gaussian-process regression for BO: isotropic Matérn 5/2 kernel on
 * 3 composition coordinates, standardised targets, Cholesky with adaptive
 * jitter, hyperparameters by grid search on the log marginal likelihood.
 */

export function matern52(r: number, lengthscale: number): number {
  const s = (Math.sqrt(5) * r) / lengthscale;
  return (1 + s + (s * s) / 3) * Math.exp(-s);
}

/** In-place lower Cholesky of an n×n row-major SPD matrix. Returns false if not PD. */
export function cholesky(a: Float64Array, n: number): boolean {
  for (let j = 0; j < n; j++) {
    let d = a[j * n + j]!;
    for (let k = 0; k < j; k++) d -= a[j * n + k]! * a[j * n + k]!;
    if (!(d > 0)) return false;
    const ljj = Math.sqrt(d);
    a[j * n + j] = ljj;
    for (let i = j + 1; i < n; i++) {
      let s = a[i * n + j]!;
      for (let k = 0; k < j; k++) s -= a[i * n + k]! * a[j * n + k]!;
      a[i * n + j] = s / ljj;
    }
    for (let k = j + 1; k < n; k++) a[j * n + k] = 0;
  }
  return true;
}

/** Solve L x = b (forward substitution). */
export function forwardSolve(
  l: Float64Array,
  n: number,
  b: ArrayLike<number>,
  out = new Float64Array(n),
): Float64Array {
  for (let i = 0; i < n; i++) {
    let s = b[i]!;
    for (let k = 0; k < i; k++) s -= l[i * n + k]! * out[k]!;
    out[i] = s / l[i * n + i]!;
  }
  return out;
}

/** Solve L^T x = b (back substitution). */
export function backSolve(
  l: Float64Array,
  n: number,
  b: ArrayLike<number>,
  out = new Float64Array(n),
): Float64Array {
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i]!;
    for (let k = i + 1; k < n; k++) s -= l[k * n + i]! * out[k]!;
    out[i] = s / l[i * n + i]!;
  }
  return out;
}

export interface GpHyper {
  readonly lengthscale: number;
  /** Noise variance in standardised units. */
  readonly noise: number;
}

export interface GpModel {
  readonly n: number;
  readonly hyper: GpHyper;
  readonly jitter: number;
  readonly mean: number;
  readonly scale: number;
  readonly logMarginal: number;
  /** Posterior mean / sd in original units at a 3-vector. */
  predict(x: ArrayLike<number>, scratch?: Float64Array): { mean: number; sd: number };
  /** Posterior mean only (O(n)); fills `kOut` with k(x, X) for a later sdFromK. */
  predictMean(x: ArrayLike<number>, kOut: Float64Array): number;
  /** Posterior sd (original units) from k(x, X) (destroys kOut). O(n^2). */
  sdFromK(kOut: Float64Array): number;
  /** Upper bound of the posterior sd from k(x, X) using the single most correlated point. O(n). */
  sdUpperFromK(kOut: Float64Array): number;
  /** Prior sd in original units (upper bound of the posterior sd). */
  readonly priorSd: number;
  /** Posterior mean (original units) at training inputs. */
  trainMean(): Float64Array;
}

function dist(xs: Float64Array, i: number, x: ArrayLike<number>): number {
  const a = xs[3 * i]! - x[0]!;
  const b = xs[3 * i + 1]! - x[1]!;
  const c = xs[3 * i + 2]! - x[2]!;
  return Math.sqrt(a * a + b * b + c * c);
}

/** Fit a GP with fixed hyperparameters. Returns null if Cholesky fails even with max jitter. */
export function fitGp(xs: Float64Array, ys: Float64Array, hyper: GpHyper): GpModel | null {
  const n = ys.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += ys[i]!;
  mean /= Math.max(1, n);
  let v = 0;
  for (let i = 0; i < n; i++) v += (ys[i]! - mean) ** 2;
  const scale = n > 1 && v > 0 ? Math.sqrt(v / (n - 1)) : 1;
  const yz = new Float64Array(n);
  for (let i = 0; i < n; i++) yz[i] = (ys[i]! - mean) / scale;

  const base = new Float64Array(n * n);
  const xj = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    base[i * n + i] = 1;
    for (let j = 0; j < i; j++) {
      xj[0] = xs[3 * j]!;
      xj[1] = xs[3 * j + 1]!;
      xj[2] = xs[3 * j + 2]!;
      const r = dist(xs, i, xj);
      const k = matern52(r, hyper.lengthscale);
      base[i * n + j] = k;
      base[j * n + i] = k;
    }
  }
  let jitter = 1e-8;
  let l: Float64Array | null = null;
  while (jitter <= 1e-1) {
    const a = base.slice();
    for (let i = 0; i < n; i++) a[i * n + i]! += hyper.noise + jitter;
    if (cholesky(a, n)) {
      l = a;
      break;
    }
    jitter *= 10;
  }
  if (!l) return null;
  const tmp = forwardSolve(l, n, yz);
  const alpha = backSolve(l, n, tmp);
  let logdet = 0;
  for (let i = 0; i < n; i++) logdet += Math.log(l[i * n + i]!);
  let quad = 0;
  for (let i = 0; i < n; i++) quad += tmp[i]! * tmp[i]!;
  const logMarginal = -0.5 * quad - logdet - 0.5 * n * Math.log(2 * Math.PI);
  const lf = l;
  return {
    n,
    hyper,
    jitter,
    mean,
    scale,
    logMarginal,
    predict(x, scratch) {
      const ks = scratch && scratch.length >= n ? scratch : new Float64Array(n);
      let mu = 0;
      for (let i = 0; i < n; i++) {
        const k = matern52(dist(xs, i, x), hyper.lengthscale);
        ks[i] = k;
        mu += k * alpha[i]!;
      }
      // v = L^-1 k*, var = k(x,x) - v·v   (forward solve inline)
      let vv = 0;
      for (let i = 0; i < n; i++) {
        let s = ks[i]!;
        for (let k = 0; k < i; k++) s -= lf[i * n + k]! * ks[k]!;
        const vi = s / lf[i * n + i]!;
        ks[i] = vi;
        vv += vi * vi;
      }
      const varz = Math.max(1e-12, 1 - vv);
      return { mean: mean + scale * mu, sd: scale * Math.sqrt(varz) };
    },
    priorSd: scale,
    predictMean(x, ks) {
      let mu = 0;
      for (let i = 0; i < n; i++) {
        const k = matern52(dist(xs, i, x), hyper.lengthscale);
        ks[i] = k;
        mu += k * alpha[i]!;
      }
      return mean + scale * mu;
    },
    sdUpperFromK(ks) {
      // Posterior variance with all data <= variance given only the most correlated point.
      let kmax = 0;
      for (let i = 0; i < n; i++) if (ks[i]! > kmax) kmax = ks[i]!;
      const denom = 1 + hyper.noise + jitter;
      return scale * Math.sqrt(Math.max(1e-12, 1 - (kmax * kmax) / denom));
    },
    sdFromK(ks) {
      let vv = 0;
      for (let i = 0; i < n; i++) {
        let s = ks[i]!;
        const row = i * n;
        for (let k = 0; k < i; k++) s -= lf[row + k]! * ks[k]!;
        const vi = s / lf[row + i]!;
        ks[i] = vi;
        vv += vi * vi;
      }
      return scale * Math.sqrt(Math.max(1e-12, 1 - vv));
    },
    trainMean() {
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let mu = 0;
        for (let j = 0; j < n; j++) {
          const k =
            i === j
              ? 1
              : matern52(
                  dist(xs, j, [xs[3 * i]!, xs[3 * i + 1]!, xs[3 * i + 2]!]),
                  hyper.lengthscale,
                );
          mu += k * alpha[j]!;
        }
        out[i] = mean + scale * mu;
      }
      return out;
    },
  };
}

/** Grid search over (lengthscale, noise) maximising the log marginal likelihood. */
export function fitGpGrid(
  xs: Float64Array,
  ys: Float64Array,
  lengthscales: readonly number[],
  noises: readonly number[],
): GpModel | null {
  let best: GpModel | null = null;
  for (const lengthscale of lengthscales) {
    for (const noise of noises) {
      const m = fitGp(xs, ys, { lengthscale, noise });
      if (m && (!best || m.logMarginal > best.logMarginal)) best = m;
    }
  }
  return best;
}

const SQRT2 = Math.SQRT2;
function erf(x: number): number {
  // Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7)
  const s = Math.sign(x);
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax);
  return s * y;
}
export const normCdf = (z: number): number => 0.5 * (1 + erf(z / SQRT2));
export const normPdf = (z: number): number => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);

/** Expected improvement for maximisation: d = mu - f_inc - xi; EI = d Φ(d/s) + s φ(d/s). */
export function expectedImprovement(mu: number, sd: number, incumbent: number, xi: number): number {
  const d = mu - incumbent - xi;
  if (sd < 1e-12) return Math.max(0, d);
  const z = d / sd;
  return d * normCdf(z) + sd * normPdf(z);
}
