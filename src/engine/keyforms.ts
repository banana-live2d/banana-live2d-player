/**
 * Parameter-driven keyform grids for deformers (zero-GC hot path, WebGL-free).
 *
 * A deformer's shape is a grid of keyforms over 1–3 parameters. Each axis names a parameter and
 * its ascending keys; `forms` holds one keyform per key combination, first axis fastest:
 * index = i0 + n0 * (i1 + n1 * i2). Between keys the shape is interpolated linearly per axis, or
 * with `interpolation: 'extended'` (Cubism's extended interpolation) along a curve through
 * neighbouring keys, so motion keeps its speed through a key instead of kinking there.
 *
 * A form may be omitted (null):
 * - on a default line (at most one axis away from its default key): no deformation there;
 * - elsewhere: synthesized additively from the default lines, e.g. for two axes
 *   F(i, j) = F(i, d1) + F(d0, j) - F(d0, d1). Authors write the edges, corners come free.
 *
 * The legacy 3x3 head poses (center/left/right/up/down/...) convert to a ParamAngleX x
 * ParamAngleY grid with keys [-30, 0, 30]; evaluation reproduces the legacy math bit for bit.
 */

import type { Head9AxisGridPose, Head9AxisGridSet, Head9AxisPoseKey } from './head9Axis.ts';

export const KEYFORM_MAX_AXES = 3;

/** One keyform: control-point deltas (canvas px); rotation deformers also carry angle/scale. */
export interface KeyformPose {
  readonly dx: readonly number[];
  readonly dy: readonly number[];
  readonly angle?: number;
  readonly scale?: number;
  /** Control-net forms only: sparse extra deltas on evaluation-lattice points (local detail). */
  readonly detail?: KeyformDetail;
}

/** Sparse lattice deltas: point indices (row-major on the lattice) and their x / y offsets. */
interface KeyformDetail {
  readonly idx: readonly number[];
  readonly dx: readonly number[];
  readonly dy: readonly number[];
}

/** Normalized keyform grid as the parser hands it to the renderer. */
export interface RigKeyforms {
  /** Parameter ids, 1..3. */
  readonly axes: readonly string[];
  /** Ascending keys per axis. */
  readonly keys: readonly (readonly number[])[];
  /** Parameter default per axis (resolved from the parameter registry). */
  readonly defaults: readonly number[];
  /** One form per key combination, first axis fastest; null = omitted. */
  readonly forms: readonly (KeyformPose | null)[];
  /**
   * 'linear' (default): straight lines between neighbouring keys. 'extended': per axis, the
   * parabola through three neighbouring keys (with exactly three keys, the parabola through all
   * of them; with more, adjacent parabolas are cross-faded along each segment). Keyforms are
   * still hit exactly; only the path between them changes.
   */
  readonly interpolation?: 'linear' | 'extended';
}

const LEGACY_X_KEYS: readonly Head9AxisPoseKey[][] = [
  // rows: AngleY -30 (down), 0, +30 (up); columns: AngleX -30 (left), 0, +30 (right)
  ['downLeft', 'down', 'downRight'],
  ['left', 'center', 'right'],
  ['upLeft', 'up', 'upRight'],
];

/** Converts legacy 3x3 head poses to a ParamAngleX x ParamAngleY keyform grid. */
export function legacyPosesToKeyforms(gridSet: Head9AxisGridSet): RigKeyforms {
  const forms: (KeyformPose | null)[] = [];
  for (let iy = 0; iy < 3; iy++) {
    for (let ix = 0; ix < 3; ix++) {
      const pose: Head9AxisGridPose | undefined = gridSet[LEGACY_X_KEYS[iy][ix]];
      forms.push(pose ?? null);
    }
  }
  return {
    axes: ['ParamAngleX', 'ParamAngleY'],
    keys: [
      [-30, 0, 30],
      [-30, 0, 30],
    ],
    defaults: [0, 0],
    forms,
  };
}

/** Form index of a key combination (first axis fastest). */
export function keyformIndex(sizes: readonly number[], idx: readonly number[]): number {
  let index = 0;
  for (let a = sizes.length - 1; a >= 0; a--) index = index * sizes[a] + idx[a];
  return index;
}

/** Number of key combinations (= forms length). */
export function keyformCount(keys: readonly (readonly number[])[]): number {
  let n = 1;
  for (const k of keys) n *= k.length;
  return n;
}

/** Default key index per axis, or -1 when the default is not one of the keys. */
function keyformDefaultIndices(kf: Pick<RigKeyforms, 'keys' | 'defaults'>): number[] {
  return kf.keys.map((k, a) => k.indexOf(kf.defaults[a]));
}

/** Per-axis key indices of a form index (inverse of keyformIndex). */
function decodeIndex(sizes: readonly number[], index: number, out: number[]): void {
  let r = index;
  for (let a = 0; a < sizes.length; a++) {
    out[a] = r % sizes[a];
    r = Math.floor(r / sizes[a]);
  }
}

export interface CompiledKeyforms {
  readonly axes: readonly string[];
  readonly keys: readonly (readonly number[])[];
  readonly defIdx: readonly number[];
  readonly sizes: readonly number[];
  /** Point count per form. */
  readonly n: number;
  /** Per form: deltas (authored, synthesized, or shared zeros). Plain numbers (float64 math). */
  readonly dx: readonly (readonly number[])[];
  readonly dy: readonly (readonly number[])[];
  /** Per form: rotation angle (deg) and scale - 1; synthesized scalars for omitted corners. */
  readonly angle: Float64Array;
  readonly scaleM1: Float64Array;
  /** Per form: true when omitted and synthesized (not authored, not a zero default line). */
  readonly synth: Uint8Array;
  /** Scratch: per-axis segment and weights. */
  readonly near: Int32Array;
  readonly far: Int32Array;
  readonly tFar: Float64Array;
  readonly idx: number[];
  /** Extended interpolation: per axis, the keys with a weight (lo..lo+cnt-1) and their weights. */
  readonly extended: boolean;
  readonly extLo: Int32Array;
  readonly extCnt: Int32Array;
  readonly extW: Float64Array[];
}

/** Precomputes synthesized forms. Throws on a form that cannot be synthesized. */
export function compileKeyforms(kf: RigKeyforms, pointCount: number): CompiledKeyforms {
  const m = kf.axes.length;
  const sizes = kf.keys.map((k) => k.length);
  const total = keyformCount(kf.keys);
  const defIdx = keyformDefaultIndices(kf);
  const zeros = new Array<number>(pointCount).fill(0);
  const dx: (readonly number[])[] = new Array(total);
  const dy: (readonly number[])[] = new Array(total);
  const angle = new Float64Array(total);
  const scaleM1 = new Float64Array(total);
  const synth = new Uint8Array(total);
  const idx = new Array<number>(m).fill(0);
  const lineIdx = new Array<number>(m).fill(0);

  // Pass 1: authored forms and zero default lines.
  for (let f = 0; f < total; f++) {
    const form = kf.forms[f];
    if (form) {
      dx[f] = form.dx;
      dy[f] = form.dy;
      angle[f] = form.angle ?? 0;
      scaleM1[f] = (form.scale ?? 1) - 1;
      continue;
    }
    decodeIndex(sizes, f, idx);
    let off = 0;
    for (let a = 0; a < m; a++) if (idx[a] !== defIdx[a]) off++;
    if (off <= 1) {
      dx[f] = zeros;
      dy[f] = zeros;
    } else {
      synth[f] = 1;
    }
  }

  // Pass 2: synthesize F = sum of default-line forms - (off - 1) * F(defaults).
  for (let f = 0; f < total; f++) {
    if (!synth[f]) continue;
    decodeIndex(sizes, f, idx);
    for (let a = 0; a < m; a++) {
      if (defIdx[a] < 0) {
        throw new Error(
          `keyform ${f} is omitted but axis "${kf.axes[a]}" has no key at its default ${kf.defaults[a]}; ` +
            'write the form or add the default key'
        );
      }
    }
    const lines: number[] = [];
    for (let a = 0; a < m; a++) {
      if (idx[a] === defIdx[a]) continue;
      for (let b = 0; b < m; b++) lineIdx[b] = b === a ? idx[a] : defIdx[b];
      lines.push(keyformIndex(sizes, lineIdx));
    }
    const base = keyformIndex(sizes, defIdx);
    const k = lines.length - 1;
    const sx = new Array<number>(pointCount);
    const sy = new Array<number>(pointCount);
    for (let i = 0; i < pointCount; i++) {
      // Two axes: gx + gy - g0, the legacy corner formula, in the same order.
      let vx = dx[lines[0]][i];
      let vy = dy[lines[0]][i];
      for (let l = 1; l < lines.length; l++) {
        vx += dx[lines[l]][i];
        vy += dy[lines[l]][i];
      }
      sx[i] = k === 1 ? vx - dx[base][i] : vx - k * dx[base][i];
      sy[i] = k === 1 ? vy - dy[base][i] : vy - k * dy[base][i];
    }
    dx[f] = sx;
    dy[f] = sy;
    let va = angle[lines[0]];
    let vs = scaleM1[lines[0]];
    for (let l = 1; l < lines.length; l++) {
      va += angle[lines[l]];
      vs += scaleM1[lines[l]];
    }
    angle[f] = k === 1 ? va - angle[base] : va - k * angle[base];
    scaleM1[f] = k === 1 ? vs - scaleM1[base] : vs - k * scaleM1[base];
  }

  return {
    axes: kf.axes,
    keys: kf.keys,
    defIdx,
    sizes,
    n: pointCount,
    dx,
    dy,
    angle,
    scaleM1,
    synth,
    near: new Int32Array(m),
    far: new Int32Array(m),
    tFar: new Float64Array(m),
    idx,
    extended: kf.interpolation === 'extended',
    extLo: new Int32Array(m),
    extCnt: new Int32Array(m),
    extW: sizes.map(() => new Float64Array(4)),
  };
}

/** Lagrange weights of keys k[i0], k[i0+1], k[i0+2] at v, added (times s) into w[0..2]. */
function addParabola(
  k: readonly number[],
  i0: number,
  v: number,
  s: number,
  w: Float64Array,
  off: number
): void {
  const a = k[i0],
    b = k[i0 + 1],
    c = k[i0 + 2];
  w[off] += (s * ((v - b) * (v - c))) / ((a - b) * (a - c));
  w[off + 1] += (s * ((v - a) * (v - c))) / ((b - a) * (b - c));
  w[off + 2] += (s * ((v - a) * (v - b))) / ((c - a) * (c - b));
}

/**
 * Extended interpolation weights per axis: lo/cnt name the keys involved and extW their weights.
 * Two keys: linear. Three: the parabola through all three. More: on segment s, the parabolas
 * through keys s-1..s+1 and s..s+2 cross-faded by the segment fraction (one at the ends).
 */
function locateExtended(c: CompiledKeyforms, params: Readonly<Record<string, number>>): void {
  for (let a = 0; a < c.axes.length; a++) {
    const k = c.keys[a];
    const nk = k.length;
    const w = c.extW[a];
    w.fill(0);
    if (nk === 1) {
      c.extLo[a] = 0;
      c.extCnt[a] = 1;
      w[0] = 1;
      continue;
    }
    const d = c.defIdx[a];
    let v = params[c.axes[a]];
    if (!Number.isFinite(v)) v = d >= 0 ? k[d] : k[0];
    if (v < k[0]) v = k[0];
    else if (v > k[nk - 1]) v = k[nk - 1];
    let s = 0;
    while (s < nk - 2 && k[s + 1] <= v) s++;
    const t = (v - k[s]) / (k[s + 1] - k[s]);
    if (nk === 2) {
      c.extLo[a] = 0;
      c.extCnt[a] = 2;
      w[0] = 1 - t;
      w[1] = t;
      continue;
    }
    const hasLeft = s >= 1; // parabola s-1..s+1
    const hasRight = s + 2 <= nk - 1; // parabola s..s+2
    const lo = hasLeft ? s - 1 : s;
    c.extLo[a] = lo;
    c.extCnt[a] = hasLeft && hasRight ? 4 : 3;
    if (hasLeft && hasRight) {
      addParabola(k, s - 1, v, 1 - t, w, 0);
      addParabola(k, s, v, t, w, 1);
    } else {
      addParabola(k, lo, v, 1, w, 0);
    }
  }
}

/** Extended-interpolation deltas: the weighted sum of forms over the per-axis weighted keys. */
function evalExtendedInto(
  c: CompiledKeyforms,
  params: Readonly<Record<string, number>>,
  outDx: Float32Array,
  outDy: Float32Array
): boolean {
  locateExtended(c, params);
  const m = c.axes.length;
  const n = c.n;
  const idx = c.idx;
  outDx.fill(0);
  outDy.fill(0);
  let combos = 1;
  for (let a = 0; a < m; a++) combos *= c.extCnt[a];
  for (let q = 0; q < combos; q++) {
    let r = q;
    let w = 1;
    for (let a = 0; a < m; a++) {
      const j = r % c.extCnt[a];
      r = (r - j) / c.extCnt[a];
      idx[a] = c.extLo[a] + j;
      w *= c.extW[a][j];
    }
    if (w === 0) continue;
    const f = keyformIndex(c.sizes, idx);
    const fx = c.dx[f];
    const fy = c.dy[f];
    for (let i = 0; i < n; i++) {
      outDx[i] += w * fx[i];
      outDy[i] += w * fy[i];
    }
  }
  for (let i = 0; i < n; i++) {
    if (Math.abs(outDx[i]) > 1e-5 || Math.abs(outDy[i]) > 1e-5) return true;
  }
  return false;
}

function evalExtendedRotationInto(
  c: CompiledKeyforms,
  params: Readonly<Record<string, number>>,
  out: Float32Array
): void {
  locateExtended(c, params);
  const m = c.axes.length;
  const idx = c.idx;
  let combos = 1;
  for (let a = 0; a < m; a++) combos *= c.extCnt[a];
  let va = 0;
  let vs = 0;
  for (let q = 0; q < combos; q++) {
    let r = q;
    let w = 1;
    for (let a = 0; a < m; a++) {
      const j = r % c.extCnt[a];
      r = (r - j) / c.extCnt[a];
      idx[a] = c.extLo[a] + j;
      w *= c.extW[a][j];
    }
    if (w === 0) continue;
    const f = keyformIndex(c.sizes, idx);
    va += w * c.angle[f];
    vs += w * c.scaleM1[f];
  }
  out[0] = va;
  out[1] = 1 + vs;
}

/**
 * Locates each axis value: the segment around it, its end nearer the default key ("near") and
 * the weight of the far end. Values are clamped to the key range; NaN reads as the default.
 */
function locate(c: CompiledKeyforms, params: Readonly<Record<string, number>>): void {
  for (let a = 0; a < c.axes.length; a++) {
    const k = c.keys[a];
    const nk = k.length;
    if (nk === 1) {
      c.near[a] = 0;
      c.far[a] = 0;
      c.tFar[a] = 0;
      continue;
    }
    const d = c.defIdx[a];
    let v = params[c.axes[a]];
    if (!Number.isFinite(v)) v = d >= 0 ? k[d] : k[0];
    if (v < k[0]) v = k[0];
    else if (v > k[nk - 1]) v = k[nk - 1];
    let s = 0;
    while (s < nk - 2 && k[s + 1] <= v) s++;
    if (d >= 0 && s + 1 <= d) {
      // Segment at or below the default: measure from its upper end.
      c.near[a] = s + 1;
      c.far[a] = s;
      c.tFar[a] = (k[s + 1] - v) / (k[s + 1] - k[s]);
    } else {
      c.near[a] = s;
      c.far[a] = s + 1;
      c.tFar[a] = (v - k[s]) / (k[s + 1] - k[s]);
    }
  }
}

/**
 * Evaluates control-point deltas into outDx/outDy (length c.n). Returns true if any output is
 * non-zero (> 1e-5 px), like the legacy 9-axis interpolation.
 */
export function evalKeyformsInto(
  c: CompiledKeyforms,
  params: Readonly<Record<string, number>>,
  outDx: Float32Array,
  outDy: Float32Array
): boolean {
  if (c.extended) return evalExtendedInto(c, params, outDx, outDy);
  locate(c, params);
  const m = c.axes.length;
  const n = c.n;
  const idx = c.idx;
  let nonZero = false;

  if (m === 2 && c.near[0] === c.defIdx[0] && c.near[1] === c.defIdx[1]) {
    idx[0] = c.far[0];
    idx[1] = c.far[1];
    const corner = keyformIndex(c.sizes, idx);
    if (c.synth[corner]) {
      // Synthesized corner next to the defaults: g0 + tx (gx - g0) + ty (gy - g0), legacy order.
      const tx = c.tFar[0];
      const ty = c.tFar[1];
      idx[0] = c.near[0];
      idx[1] = c.near[1];
      const g0 = keyformIndex(c.sizes, idx);
      idx[0] = c.far[0];
      const gx = keyformIndex(c.sizes, idx);
      idx[0] = c.near[0];
      idx[1] = c.far[1];
      const gy = keyformIndex(c.sizes, idx);
      const g0x = c.dx[g0],
        g0y = c.dy[g0],
        gxx = c.dx[gx],
        gxy = c.dy[gx],
        gyx = c.dx[gy],
        gyy = c.dy[gy];
      const w0 = 1 - tx - ty;
      for (let i = 0; i < n; i++) {
        const dx = g0x[i] * w0 + gxx[i] * tx + gyx[i] * ty;
        const dy = g0y[i] * w0 + gxy[i] * tx + gyy[i] * ty;
        outDx[i] = dx;
        outDy[i] = dy;
        if (!nonZero && (Math.abs(dx) > 1e-5 || Math.abs(dy) > 1e-5)) nonZero = true;
      }
      return nonZero;
    }
  }

  // General multilinear blend over the 2^m cell corners; bit a set = axis a at its far key.
  const corners = 1 << m;
  for (let i = 0; i < n; i++) {
    let sx = 0;
    let sy = 0;
    for (let mask = 0; mask < corners; mask++) {
      let w = 1;
      for (let a = 0; a < m; a++) {
        const far = (mask >> a) & 1;
        idx[a] = far ? c.far[a] : c.near[a];
        w = a === 0 ? (far ? c.tFar[0] : 1 - c.tFar[0]) : w * (far ? c.tFar[a] : 1 - c.tFar[a]);
      }
      const f = keyformIndex(c.sizes, idx);
      if (mask === 0) {
        sx = c.dx[f][i] * w;
        sy = c.dy[f][i] * w;
      } else {
        sx += c.dx[f][i] * w;
        sy += c.dy[f][i] * w;
      }
    }
    outDx[i] = sx;
    outDy[i] = sy;
    if (!nonZero && (Math.abs(sx) > 1e-5 || Math.abs(sy) > 1e-5)) nonZero = true;
  }
  return nonZero;
}

/** Evaluates a rotation deformer's angle (deg) into out[0] and scale into out[1]. */
export function evalKeyformsRotationInto(
  c: CompiledKeyforms,
  params: Readonly<Record<string, number>>,
  out: Float32Array
): void {
  if (c.extended) {
    evalExtendedRotationInto(c, params, out);
    return;
  }
  locate(c, params);
  const m = c.axes.length;
  const idx = c.idx;
  const corners = 1 << m;
  for (let s = 0; s < 2; s++) {
    const vals = s === 1 ? c.scaleM1 : c.angle;
    let v = 0;
    for (let mask = 0; mask < corners; mask++) {
      // Legacy order: value * w_axis0 * w_axis1 (left to right).
      let term = 0;
      for (let a = 0; a < m; a++) {
        const far = (mask >> a) & 1;
        idx[a] = far ? c.far[a] : c.near[a];
      }
      term = vals[keyformIndex(c.sizes, idx)];
      for (let a = 0; a < m; a++) {
        const far = (mask >> a) & 1;
        term = term * (far ? c.tFar[a] : 1 - c.tFar[a]);
      }
      v = mask === 0 ? term : v + term;
    }
    out[s] = s === 1 ? 1 + v : v;
  }
}
