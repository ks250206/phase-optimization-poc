/** Small dense linear algebra on 4x4 systems (row-major Float64Array). */

export type Mat4 = Float64Array; // length 16, row-major

/**
 * Invert a 4x4 matrix with partial-pivot Gauss–Jordan elimination.
 * Returns null if singular (|pivot| < tol scaled by max abs entry).
 */
export function invert4(a: Mat4, tol = 1e-12): Mat4 | null {
  const m = new Float64Array(32);
  let scale = 0;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      m[r * 8 + c] = a[r * 4 + c]!;
      scale = Math.max(scale, Math.abs(a[r * 4 + c]!));
    }
    m[r * 8 + 4 + r] = 1;
  }
  if (scale === 0) return null;
  for (let c = 0; c < 4; c++) {
    let piv = c;
    for (let r = c + 1; r < 4; r++)
      if (Math.abs(m[r * 8 + c]!) > Math.abs(m[piv * 8 + c]!)) piv = r;
    if (Math.abs(m[piv * 8 + c]!) < tol * scale) return null;
    if (piv !== c) {
      for (let k = 0; k < 8; k++) {
        const t = m[c * 8 + k]!;
        m[c * 8 + k] = m[piv * 8 + k]!;
        m[piv * 8 + k] = t;
      }
    }
    const d = m[c * 8 + c]!;
    for (let k = 0; k < 8; k++) m[c * 8 + k]! /= d;
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const f = m[r * 8 + c]!;
      if (f === 0) continue;
      for (let k = 0; k < 8; k++) m[r * 8 + k]! -= f * m[c * 8 + k]!;
    }
  }
  const inv = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) inv[r * 4 + c] = m[r * 8 + 4 + c]!;
  return inv;
}

/** y = A x for 4x4 A. */
export function mulVec4<T extends Float64Array>(
  a: Mat4,
  x: ArrayLike<number>,
  out: T = new Float64Array(4) as T,
): T {
  for (let r = 0; r < 4; r++) {
    out[r] =
      a[r * 4]! * x[0]! + a[r * 4 + 1]! * x[1]! + a[r * 4 + 2]! * x[2]! + a[r * 4 + 3]! * x[3]!;
  }
  return out;
}

/** y = A^T x for 4x4 A. */
export function mulVec4T<T extends Float64Array>(
  a: Mat4,
  x: ArrayLike<number>,
  out: T = new Float64Array(4) as T,
): T {
  for (let c = 0; c < 4; c++) {
    out[c] = a[c]! * x[0]! + a[4 + c]! * x[1]! + a[8 + c]! * x[2]! + a[12 + c]! * x[3]!;
  }
  return out;
}

/** Infinity-norm condition number estimate ||A|| * ||A^-1||. */
export function condInf(a: Mat4, inv: Mat4): number {
  const norm = (m: Mat4) => {
    let best = 0;
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let c = 0; c < 4; c++) s += Math.abs(m[r * 4 + c]!);
      best = Math.max(best, s);
    }
    return best;
  };
  return norm(a) * norm(inv);
}
