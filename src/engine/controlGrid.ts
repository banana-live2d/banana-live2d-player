/**
 * Control grids for warp deformers: author a few Bezier control points, evaluate a finer lattice.
 *
 * A warp deformer with `control: [cu, cv]` stores, per keyform, the deltas of a tensor-product
 * Bezier surface of degree cu x cv, i.e. (cu+1) x (cv+1) control points, row-major. The parser
 * samples that surface at every point of the deformer's evaluation lattice [cols, rows] (at
 * u = c/cols, v = r/rows) and hands the renderer ordinary lattice keyforms, so evaluation,
 * nesting and physics are unchanged. The map from control points to lattice points is linear, so
 * keyform interpolation, omitted-corner synthesis and mirroring commute with it: they can run on
 * the control points before expansion.
 *
 * A control form may add `detail`: sparse deltas on single lattice points, for local features a
 * smooth surface cannot make (a chin row, an eyelid kink). Smooth base + few details is usually far
 * smaller than the full lattice and is what an author (human or AI) can reason about.
 */
import type { KeyformPose, RigKeyforms } from './keyforms.ts';

export const CONTROL_MAX_DEGREE = 6;

function binomial(n: number, k: number): number {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
}

function bernstein(n: number, i: number, t: number): number {
  return binomial(n, i) * t ** i * (1 - t) ** (n - i);
}

/**
 * Row-major matrix (lattice points x control points): lattice delta = M * control delta.
 * Lattice point (c, r) is at (c/cols, r/rows); control point (i, j) has weight B_i^cu(u) B_j^cv(v).
 */
export function controlMatrix(cols: number, rows: number, cu: number, cv: number): Float64Array {
  const n = (cols + 1) * (rows + 1);
  const k = (cu + 1) * (cv + 1);
  const m = new Float64Array(n * k);
  for (let r = 0; r <= rows; r++) {
    const bv = Array.from({ length: cv + 1 }, (_, j) => bernstein(cv, j, r / rows));
    for (let c = 0; c <= cols; c++) {
      const bu = Array.from({ length: cu + 1 }, (_, i) => bernstein(cu, i, c / cols));
      const row = (r * (cols + 1) + c) * k;
      for (let j = 0; j <= cv; j++)
        for (let i = 0; i <= cu; i++) m[row + j * (cu + 1) + i] = bu[i] * bv[j];
    }
  }
  return m;
}

/** Lattice deltas of one control-point keyform. */
export function expandPose(pose: KeyformPose, m: Float64Array, latticePoints: number): KeyformPose {
  const k = pose.dx.length;
  const dx = new Array<number>(latticePoints).fill(0);
  const dy = new Array<number>(latticePoints).fill(0);
  for (let p = 0; p < latticePoints; p++) {
    let sx = 0;
    let sy = 0;
    for (let q = 0; q < k; q++) {
      const w = m[p * k + q];
      if (w === 0) continue;
      sx += w * pose.dx[q];
      sy += w * pose.dy[q];
    }
    dx[p] = sx;
    dy[p] = sy;
  }
  if (pose.detail) {
    // Local detail on top of the smooth surface.
    pose.detail.idx.forEach((p, i) => {
      dx[p] += pose.detail!.dx[i];
      dy[p] += pose.detail!.dy[i];
    });
  }
  return { dx, dy };
}

/** The keyform grid with every control-point form sampled onto the evaluation lattice. */
export function expandKeyforms(
  kf: RigKeyforms,
  cols: number,
  rows: number,
  cu: number,
  cv: number
): RigKeyforms {
  const m = controlMatrix(cols, rows, cu, cv);
  const n = (cols + 1) * (rows + 1);
  return { ...kf, forms: kf.forms.map((f) => (f ? expandPose(f, m, n) : null)) };
}
