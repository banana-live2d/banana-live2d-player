/**
 * Blend layers: weighted differences added on top of the main keyform result.
 *
 * A blend is driven by one parameter over ascending keys; the first key is the base (nothing
 * added), later keys carry differences, interpolated linearly in between and held past the ends.
 * A blend can add to deformer shapes (control points or lattice points, like the deformer's own
 * keyforms; rotation deformers: origin, angle, scale) and to part opacity. Several blends on the
 * same thing simply add; opacity is clamped to 0..1 afterwards.
 *
 * Per-vertex shapes on a part (written as soft move brushes, or as raw vertex offsets tied to a
 * mesh hash) are added to the part's rest positions before the deformer chain, so they ride
 * every head angle and expression. Brushes name canvas positions, not vertex numbers: they fit
 * any mesh, survive regenerating it, and mirror onto the twin part whatever its mesh.
 *
 * Why: expressions and mouth shapes on top of a 3x3 head grid would multiply keyforms; a blend
 * adds one small difference that works at every head angle (the same idea as blend shapes and
 * additive deform keys in professional tools, described in their public manuals).
 */
import type { RigKeyforms } from './keyforms.ts';

export interface RigBlendDeformerTarget {
  /** Index into the manifest's deformer list. */
  readonly deformer: number;
  /** One-axis keyform grid over the blend's parameter, lattice-sized, base form zero. */
  readonly keyforms: RigKeyforms;
}

/** Soft move: points within the ellipse at `at` (radii r) move by `move`, smoothly fading out. */
export interface VertexBrush {
  readonly at: readonly [number, number];
  readonly r: readonly [number, number];
  readonly move: readonly [number, number];
}

/** Raw per-vertex offsets on a custom mesh (sparse: vertex indices and their x / y deltas). */
interface VertexOffsets {
  readonly idx: readonly number[];
  readonly dx: readonly number[];
  readonly dy: readonly number[];
}

/** One key's per-vertex shape: brushes and/or raw offsets (index 0 = base = empty). */
export interface VertexShape {
  readonly brushes: readonly VertexBrush[];
  readonly offsets?: VertexOffsets;
}

export interface RigBlendPartTarget {
  readonly part: string;
  /** Opacity difference per key (index 0 = base = 0). */
  readonly opacity: readonly number[];
  /** Per-vertex shape per key, or absent when the blend changes only opacity. */
  readonly shapes?: readonly VertexShape[];
  /** Mesh hash the raw offsets were written against. */
  readonly meshHash?: string;
}

/** Weight of a brush at distance (dx, dy) from its centre: (1 - q)^2 with q = (dx/rx)^2 + (dy/ry)^2. */
export function brushWeight(dx: number, dy: number, rx: number, ry: number): number {
  if (rx <= 0 || ry <= 0) return 0;
  const q = (dx / rx) ** 2 + (dy / ry) ** 2;
  return q >= 1 || !Number.isFinite(q) ? 0 : (1 - q) * (1 - q);
}

/** Dense per-vertex offsets of one shape on rest positions [x0, y0, ...]; adds into out (length 2n). */
export function addVertexShapeInto(
  shape: VertexShape,
  rest: ArrayLike<number>,
  out: Float32Array
): void {
  for (const b of shape.brushes) {
    for (let i = 0; i < rest.length; i += 2) {
      const w = brushWeight(rest[i] - b.at[0], rest[i + 1] - b.at[1], b.r[0], b.r[1]);
      if (w > 0) {
        out[i] += w * b.move[0];
        out[i + 1] += w * b.move[1];
      }
    }
  }
  const o = shape.offsets;
  if (o)
    for (let k = 0; k < o.idx.length; k++) {
      out[2 * o.idx[k]] += o.dx[k];
      out[2 * o.idx[k] + 1] += o.dy[k];
    }
}

/** Brushes mirrored across the vertical line x = axisX. */
export function mirrorBrushes(brushes: readonly VertexBrush[], axisX: number): VertexBrush[] {
  return brushes.map((b) => ({
    at: [2 * axisX - b.at[0], b.at[1]],
    r: [b.r[0], b.r[1]],
    move: [-b.move[0], b.move[1]],
  }));
}

/** Piecewise-linear weights of keys at v (held past the ends): [lower key, upper key, t]. */
export function blendSegment(keys: readonly number[], v: number): [number, number, number] {
  const n = keys.length;
  if (!(v > keys[0])) return [0, 0, 0];
  if (v >= keys[n - 1]) return [n - 1, n - 1, 0];
  let k = 0;
  while (k < n - 2 && v > keys[k + 1]) k++;
  return [k, k + 1, (v - keys[k]) / (keys[k + 1] - keys[k])];
}

export interface RigBlend {
  readonly id: string;
  readonly param: string;
  readonly keys: readonly number[];
  readonly deformers: readonly RigBlendDeformerTarget[];
  readonly parts: readonly RigBlendPartTarget[];
  /** Set when built as the mirror image of another blend. */
  readonly mirrorOf?: string;
}

/** Piecewise-linear value over ascending keys, held past the ends; NaN reads as the base. */
export function evalBlendScalar(
  keys: readonly number[],
  values: readonly number[],
  v: number
): number {
  const n = keys.length;
  if (!Number.isFinite(v) || v <= keys[0]) return values[0];
  if (v >= keys[n - 1]) return values[n - 1];
  let s = 0;
  while (s < n - 2 && keys[s + 1] <= v) s++;
  const t = (v - keys[s]) / (keys[s + 1] - keys[s]);
  return values[s] + (values[s + 1] - values[s]) * t;
}
