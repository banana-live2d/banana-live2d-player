/**
 * Pure grid-winding and fold-prevention helpers for 2D canvas-space (Y-down) rectangular meshes.
 *
 * Uses the numerically stable Citardauq root for quadratic signed-area bounds and a local
 * area-gradient projection so a single nearly edge-on cell never freezes the rest of a mesh.
 */

/** Signed double area of a projected triangle, in canvas (Y-down) coordinates. */
function area(p: Float32Array, a: number, b: number, c: number): number {
  return (p[b] - p[a]) * (p[c + 1] - p[a + 1]) - (p[c] - p[a]) * (p[b + 1] - p[a + 1]);
}

/** With a rest grid, flag near-folds early so the 10% area guard can engage smoothly. */
export function hasGridFold(
  p: Float32Array,
  cols: number,
  rows: number,
  base?: Float32Array
): boolean {
  const stride = 2 * (cols + 1);
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const a = row * stride + col * 2;
      const b = a + stride;
      // Both triangles have equal rest area in an axis-aligned source grid.
      const floor = base ? 0.2 * area(base, a, a + 2, b) : 0;
      if (area(p, a, a + 2, b) <= floor || area(p, a + 2, b + 2, b) <= floor) return true;
    }
  }
  return false;
}

/**
 * Checks only for genuine triangle inversions (`area <= 0`) inside grid cells whose rest-pose
 * rectangle overlaps `[minX, maxX] x [minY, maxY]`.
 *
 * Foreshortened (but still front-facing) silhouette cells or pre-existing folds outside the
 * deformed region are skipped without triggering a redundant second deformation pass.
 */
export function hasGridFoldInRegion(
  p: Float32Array,
  base: Float32Array,
  cols: number,
  rows: number,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number
): boolean {
  const stride = 2 * (cols + 1);
  for (let row = 0; row < rows; row++) {
    const r0 = row * stride;
    const r1 = r0 + stride;
    if (base[r1 + 1] <= minY || base[r0 + 1] >= maxY) continue;
    for (let col = 0; col < cols; col++) {
      const a = r0 + col * 2;
      const b = r1 + col * 2;
      if (base[a + 2] <= minX || base[a] >= maxX) continue;
      if (area(p, a, a + 2, b) <= 0 || area(p, a + 2, b + 2, b) <= 0) return true;
    }
  }
  return false;
}

/**
 * Signed double area along the blend is A + Bt + Ct^2. Stop before a
 * front-facing triangle shrinks below 10% of its original projected area.
 */
function triangleLimit(
  p: Float32Array,
  target: Float32Array,
  a: number,
  b: number,
  c: number,
  limit: number
): number {
  const ux = p[b] - p[a];
  const uy = p[b + 1] - p[a + 1];
  const vx = p[c] - p[a];
  const vy = p[c + 1] - p[a + 1];
  const referenceArea = ux * vy - uy * vx;
  const margin = 0.9 * referenceArea;
  // A fold already present in the reference pose cannot be repaired by reducing this blend.
  if (margin <= 0) return limit;
  const dux = target[b] - target[a] - ux;
  const duy = target[b + 1] - target[a + 1] - uy;
  const dvx = target[c] - target[a] - vx;
  const dvy = target[c + 1] - target[a + 1] - vy;
  const linear = ux * dvy - uy * dvx + dux * vy - duy * vx;
  const quadratic = dux * dvy - duy * dvx;
  // A convex quadratic can dip below the floor even if both ends are safe.
  const interiorMin = linear < 0 && linear + 2 * quadratic * limit > 0;
  if (!interiorMin && margin + limit * (linear + limit * quadratic) >= 0) return limit;
  const discriminant = linear * linear - 4 * quadratic * margin;
  if (discriminant < 0) {
    // No crossing. Release the tangent limit continuously between the 10% floor
    // and the 20% near-fold threshold used by hasGridFold.
    const clearance = -discriminant / (4 * quadratic);
    const band = 0.1 * referenceArea;
    if (clearance >= band) return limit;
    const tangent = (2 * margin) / -linear;
    return Math.min(limit, tangent + (1 - tangent) * (clearance / band));
  }
  const root = Math.sqrt(discriminant);
  // First positive root, avoiding catastrophic cancellation in both sign regimes:
  // when linear > 0 and quadratic < 0, use the standard form (linear + root) / (-2 * quadratic);
  // otherwise use the Citardauq form (2 * margin) / (root - linear), which also covers linear === 0
  // and quadratic === 0.
  const firstPositiveRoot =
    linear > 0 && quadratic < 0
      ? (linear + root) / (-2 * quadratic)
      : (2 * margin) / (root - linear);
  return Math.min(limit, firstPositiveRoot);
}

/** One safe blend weight for both triangles of every cell, with absolute XY inputs. */
export function limitGridBlend(
  rest: Float32Array,
  target: Float32Array,
  cols: number,
  rows: number
): number {
  const stride = 2 * (cols + 1);
  let limit = 1;
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const a = row * stride + col * 2;
      const b = a + stride;
      limit = triangleLimit(rest, target, a, a + 2, b, limit);
      limit = triangleLimit(rest, target, a + 2, b + 2, b, limit);
    }
  }
  return limit;
}

/**
 * Project the three vertices along the signed area gradient. Keep a small
 * fraction of the previous area, without amplifying an existing fold.
 */
function restoreArea(p: Float32Array, ref: Float32Array, a: number, b: number, c: number): boolean {
  const before = area(ref, a, b, c);
  const areaBefore = area(p, a, b, c);
  // Near edge-on, 10% of an already tiny area can be lost on Float32 writeback.
  // Never require more area than the reference pose itself provides.
  const deficit = Math.min(before, Math.max(0.001, before * 0.1)) - areaBefore;
  if (deficit <= 0) return false;
  const ax0 = p[a],
    ay0 = p[a + 1],
    bx0 = p[b],
    by0 = p[b + 1],
    cx0 = p[c],
    cy0 = p[c + 1];
  const ax = by0 - cy0;
  const ay = cx0 - bx0;
  const bx = cy0 - ay0;
  const by = ax0 - cx0;
  const cx = ay0 - by0;
  const cy = bx0 - ax0;
  const norm = ax * ax + ay * ay + bx * bx + by * by + cx * cx + cy * cy;
  if (norm === 0) return false;
  // Bound the correction by the edge lengths on nearly collapsed cells.
  const t = Math.min(1, deficit / norm);
  p[a] += t * ax;
  p[a + 1] += t * ay;
  p[b] += t * bx;
  p[b + 1] += t * by;
  p[c] += t * cx;
  p[c + 1] += t * cy;
  // On a symmetric inverted triangle (e.g. inverted equilateral), the area gradient points
  // strictly toward the centroid so gradient steps collapse instead of flipping winding back.
  // By Weitzenböck's inequality, norm^2 >= 12 * A^2 with equality iff the triangle is equilateral,
  // where the maximum area reachable along any gradient step is (norm^2 - 12 * A^2) / (-12 * A) = 0.
  // Only trigger vertex reflection in that stagnant regime so adjacent non-equilateral cells still
  // relax cooperatively.
  if (areaBefore < 0 && area(p, a, b, c) <= 0 && norm * norm <= 12.01 * areaBefore * areaBefore) {
    const mx = (ax0 + bx0 + cx0) / 3;
    const my = (ay0 + by0 + cy0) / 3;
    const da = (ax0 - mx) ** 2 + (ay0 - my) ** 2;
    const db = (bx0 - mx) ** 2 + (by0 - my) ** 2;
    const dc = (cx0 - mx) ** 2 + (cy0 - my) ** 2;
    let vi = a,
      vx = ax0,
      vy = ay0,
      ux = bx0,
      uy = by0,
      wx = cx0,
      wy = cy0;
    if (db >= da && db >= dc) {
      vi = b;
      vx = bx0;
      vy = by0;
      ux = cx0;
      uy = cy0;
      wx = ax0;
      wy = ay0;
    } else if (dc >= da && dc >= db) {
      vi = c;
      vx = cx0;
      vy = cy0;
      ux = ax0;
      uy = ay0;
      wx = bx0;
      wy = by0;
    }
    const ex = wx - ux;
    const ey = wy - uy;
    const len2 = ex * ex + ey * ey;
    if (len2 > 0) {
      const proj = ((vx - ux) * ex + (vy - uy) * ey) / len2;
      const fx = ux + proj * ex;
      const fy = uy + proj * ey;
      p[a] = ax0;
      p[a + 1] = ay0;
      p[b] = bx0;
      p[b + 1] = by0;
      p[c] = cx0;
      p[c + 1] = cy0;
      p[vi] = 2 * fx - vx;
      p[vi + 1] = 2 * fy - vy;
    }
  }
  return true;
}

/**
 * Adjacent triangles share vertices. Relax their area constraints locally
 * so one nearly edge-on triangle cannot stop the whole jaw.
 */
export function restoreGridWinding(
  ref: Float32Array,
  p: Float32Array,
  cols: number,
  rows: number
): void {
  const stride = 2 * (cols + 1);
  for (let pass = 0; pass < 12; pass++) {
    let changed = false;
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const a = row * stride + col * 2;
        const b = a + stride;
        if (restoreArea(p, ref, a, a + 2, b)) changed = true;
        if (restoreArea(p, ref, a + 2, b + 2, b)) changed = true;
      }
    }
    if (!changed) return;
  }
}
