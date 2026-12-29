/**
 * The head's deformer tree: the warps and rotations a rig declares, each with its keyforms, and
 * the code that places a point through them. Nothing here touches WebGL, so the tests run the
 * same arithmetic the renderer does.
 *
 * The first rigs gave every deformer up to nine poses, one for each combination of the head
 * turned left / not / right and tilted down / not / up. Those rigs still load: the parser turns
 * the nine poses into a keyform grid over ParamAngleX and ParamAngleY. The pose types and the
 * reference blend at the end of this file exist for that conversion and its tests.
 */

import type { RigKeyforms } from './keyforms.ts';

/** A box on the canvas, in pixels. */
export type Head9AxisRect = Readonly<{ x: number; y: number; w: number; h: number }>;

/**
 * One pose of a deformer: an offset for each of its points, row by row, in canvas pixels. A
 * rotation deformer has a single point (its origin) and may also turn (`angle`, degrees) and
 * grow (`scale`, 1 = unchanged).
 */
export type Head9AxisGridPose = Readonly<{
  dx: readonly number[];
  dy: readonly number[];
  angle?: number;
  scale?: number;
}>;

/**
 * The nine pose names of an old rig, and where each sits: [turn, tilt], each -1, 0 or 1, for a
 * head angle of -30, 0 or +30 degrees on that axis.
 */
const POSE_AT = {
  center: [0, 0],
  left: [-1, 0],
  right: [1, 0],
  up: [0, 1],
  down: [0, -1],
  upLeft: [-1, 1],
  upRight: [1, 1],
  downLeft: [-1, -1],
  downRight: [1, -1],
} as const;

export type Head9AxisPoseKey = keyof typeof POSE_AT;
export const HEAD_9_AXIS_POSE_KEYS = Object.keys(POSE_AT) as readonly Head9AxisPoseKey[];

/** The poses an old rig gives one deformer. Any of them may be missing. */
export type Head9AxisGridSet = { readonly [K in Head9AxisPoseKey]?: Head9AxisGridPose };

/**
 * A deformer in a nested deformer tree, with one keyform per 3x3 head pose.
 *
 * Children are nested inside their parent: a child warp's grid points (and a child
 * rotation deformer's origin) live in the parent's space and are carried through the parent's
 * current deformation, and a vertex is placed by its own deformer's final grid. So dragging a
 * parent carries every child along, and a child keeps its shape relative to the deformed parent.
 *
 * - warp (default): a lattice of grid points, interpolated bilinearly; points outside the box
 *   are extrapolated linearly from the edge cells.
 * - rotation: an origin, angle and scale. Everything under it moves rigidly (translate, rotate,
 *   scale), so a warp above it cannot distort it: its origin follows the parent warp and its
 *   angle follows the parent's local turn at the origin.
 */
export interface Head9AxisDeformer extends Head9AxisGridSet {
  readonly id: string;
  /** Display name for editors. */
  readonly name?: string;
  /** Parent deformer id, or undefined for a root. */
  readonly parent?: string;
  /** Parts bound directly to this deformer (each part binds to at most one deformer). */
  readonly parts: readonly string[];
  /** Rest-space canvas box the grid spans. Vertices outside use the clamped edge value. */
  readonly bounds: Head9AxisRect;
  /**
   * Warp lattice: [columns, rows] of divisions. The keyform grids then hold
   * (columns + 1) * (rows + 1) points, row-major, interpolated bilinearly as a warp
   * deformer. Omitted, the keyforms are the 4x4 cubic Bezier grids used everywhere else.
   */
  readonly lattice?: readonly [number, number];
  /** 'warp' (default) or 'rotation'. */
  readonly type?: 'warp' | 'rotation';
  /** Rotation deformers: rest-space pivot. Their keyforms hold one point (origin offset). */
  readonly origin?: readonly [number, number];
  /**
   * Parameter-driven keyform grid. The parser always fills it (legacy 3x3 poses convert to a
   * ParamAngleX x ParamAngleY grid); the renderer reads only this.
   */
  readonly keyforms?: RigKeyforms;
  /** Set when this deformer was built as the mirror image of another one (rig.json `mirrorOf`). */
  readonly mirrorOf?: string;
  /** Bezier control-net degree [u, v] when the keyforms were authored as control points. */
  readonly control?: readonly [number, number];
  /** The authored control-point keyforms (keyforms holds them sampled onto the lattice). */
  readonly controlKeyforms?: RigKeyforms;
}

/** Number of keyform points a deformer stores per pose. */
export function head9AxisDeformerPointCount(
  def: Pick<Head9AxisDeformer, 'lattice' | 'type'>
): number {
  if (def.type === 'rotation') return 1;
  return def.lattice ? (def.lattice[0] + 1) * (def.lattice[1] + 1) : 16;
}

/**
 * Per-frame state of one deformer in a nested tree. Build with createHead9AxisDeformerState,
 * refresh parents before children with updateHead9AxisDeformerState, then place points with
 * mapHead9AxisPointInto.
 */
export interface Head9AxisDeformerState {
  readonly rotation: boolean;
  /** Index of the parent state, or -1. */
  readonly parent: number;
  readonly cols: number;
  readonly rows: number;
  readonly bx: number;
  readonly by: number;
  readonly bw: number;
  readonly bh: number;
  /** Warp: final grid point positions (rest space of the root). */
  readonly finalX: Float32Array;
  readonly finalY: Float32Array;
  /** Rotation: rest origin, final origin, final rotation (cos/sin, scale folded in). */
  readonly ox0: number;
  readonly oy0: number;
  ox: number;
  oy: number;
  m00: number;
  m01: number;
  m10: number;
  m11: number;
}

export function createHead9AxisDeformerState(
  def: Pick<Head9AxisDeformer, 'lattice' | 'type' | 'origin' | 'bounds'>,
  parent: number
): Head9AxisDeformerState {
  const rotation = def.type === 'rotation';
  const cols = rotation ? 1 : def.lattice ? def.lattice[0] : 3;
  const rows = rotation ? 1 : def.lattice ? def.lattice[1] : 3;
  const n = rotation ? 0 : (cols + 1) * (rows + 1);
  const o = def.origin ?? [def.bounds.x + def.bounds.w / 2, def.bounds.y + def.bounds.h / 2];
  const st: Head9AxisDeformerState = {
    rotation,
    parent,
    cols,
    rows,
    bx: def.bounds.x,
    by: def.bounds.y,
    bw: Math.max(1e-6, def.bounds.w),
    bh: Math.max(1e-6, def.bounds.h),
    finalX: new Float32Array(n),
    finalY: new Float32Array(n),
    ox0: o[0],
    oy0: o[1],
    ox: o[0],
    oy: o[1],
    m00: 1,
    m01: 0,
    m10: 0,
    m11: 1,
  };
  return st;
}

/**
 * Recomputes one deformer's final shape from its live keyform values and its (already updated)
 * parent. Warp: live dx/dy per grid point. Rotation: live dx[0]/dy[0] origin offset, angle in
 * degrees, scale. Lattice-less (4x4 Bezier) warps are not nested; they keep their rest grid.
 */
export function updateHead9AxisDeformerState(
  states: readonly Head9AxisDeformerState[],
  index: number,
  liveDx: ArrayLike<number>,
  liveDy: ArrayLike<number>,
  angleDeg = 0,
  scale = 1,
  out: Float32Array = new Float32Array(2)
): void {
  const st = states[index];
  const parent = st.parent;
  if (st.rotation) {
    let ox = st.ox0 + (liveDx[0] ?? 0);
    let oy = st.oy0 + (liveDy[0] ?? 0);
    let parentAngle = 0;
    if (parent >= 0) {
      mapHead9AxisPointInto(states, parent, ox, oy, out);
      const px = out[0];
      const py = out[1];
      // The parent's local turn at the origin, measured from a short probe step.
      mapHead9AxisPointInto(states, parent, ox + 10, oy, out);
      parentAngle = Math.atan2(out[1] - py, out[0] - px);
      ox = px;
      oy = py;
    }
    const a = (angleDeg * Math.PI) / 180 + parentAngle;
    const c = Math.cos(a) * scale;
    const s = Math.sin(a) * scale;
    st.ox = ox;
    st.oy = oy;
    st.m00 = c;
    st.m01 = -s;
    st.m10 = s;
    st.m11 = c;
    return;
  }
  const cols = st.cols;
  const rows = st.rows;
  for (let j = 0, k = 0; j <= rows; j++) {
    for (let i = 0; i <= cols; i++, k++) {
      let x = st.bx + (st.bw * i) / cols + (liveDx[k] ?? 0);
      let y = st.by + (st.bh * j) / rows + (liveDy[k] ?? 0);
      if (parent >= 0) {
        mapHead9AxisPointInto(states, parent, x, y, out);
        x = out[0];
        y = out[1];
      }
      st.finalX[k] = x;
      st.finalY[k] = y;
    }
  }
}

/**
 * Final position of rest-space point (x, y) placed by deformer `index` (writes out[0], out[1]).
 * Warp: bilinear in the final grid, extrapolated linearly outside the box.
 * Rotation: rigid transform about the origin.
 */
export function mapHead9AxisPointInto(
  states: readonly Head9AxisDeformerState[],
  index: number,
  x: number,
  y: number,
  out: Float32Array
): void {
  const st = states[index];
  if (st.rotation) {
    const dx = x - st.ox0;
    const dy = y - st.oy0;
    out[0] = st.ox + st.m00 * dx + st.m01 * dy;
    out[1] = st.oy + st.m10 * dx + st.m11 * dy;
    return;
  }
  const cols = st.cols;
  const rows = st.rows;
  const fu = ((x - st.bx) / st.bw) * cols;
  const fv = ((y - st.by) / st.bh) * rows;
  let i = Math.floor(fu);
  let j = Math.floor(fv);
  if (i > cols - 1) i = cols - 1;
  if (i < 0) i = 0;
  if (j > rows - 1) j = rows - 1;
  if (j < 0) j = 0;
  const tu = fu - i;
  const tv = fv - j;
  const stride = cols + 1;
  const k00 = j * stride + i;
  const k10 = k00 + 1;
  const k01 = k00 + stride;
  const k11 = k01 + 1;
  const w00 = (1 - tu) * (1 - tv);
  const w10 = tu * (1 - tv);
  const w01 = (1 - tu) * tv;
  const w11 = tu * tv;
  const fx = st.finalX;
  const fy = st.finalY;
  out[0] = fx[k00] * w00 + fx[k10] * w10 + fx[k01] * w01 + fx[k11] * w11;
  out[1] = fy[k00] * w00 + fy[k10] * w10 + fy[k01] * w01 + fy[k11] * w11;
}

/** How much a pose at `at` (-1, 0 or 1 on one axis) counts at angle `v` on that axis. */
function poseShare(at: number, v: number): number {
  return at === 0 ? 1 - Math.abs(v) : Math.max(0, at * v);
}

/**
 * The angle (out[0], degrees) and scale (out[1]) an old rig's poses give a rotation deformer at a
 * head angle (`turn`, `tilt`: -1 to 1). A missing pose neither turns nor grows, except a diagonal:
 * without it the side pose and the up or down pose add up.
 */
export function interpolateHead9AxisRotation(
  poses: Head9AxisGridSet,
  turn: number,
  tilt: number,
  out: Float32Array
): void {
  const x = unitTurn(turn);
  const y = unitTurn(tilt);
  const angleOf = (key: Head9AxisPoseKey): number => poses[key]?.angle ?? 0;
  const growthOf = (key: Head9AxisPoseKey): number => (poses[key]?.scale ?? 1) - 1;
  const mix = (valueOf: (key: Head9AxisPoseKey) => number): number => {
    let sum = 0;
    for (const key of HEAD_9_AXIS_POSE_KEYS) {
      const [atX, atY] = POSE_AT[key];
      const weight = poseShare(atX, x) * poseShare(atY, y);
      if (weight === 0) continue;
      const added =
        atX !== 0 && atY !== 0 && !poses[key]
          ? valueOf(atX < 0 ? 'left' : 'right') +
            valueOf(atY < 0 ? 'down' : 'up') -
            valueOf('center')
          : valueOf(key);
      sum += added * weight;
    }
    return sum;
  };
  out[0] = mix(angleOf);
  out[1] = 1 + mix(growthOf);
}

/** What a rig says about turning its head (rig.json `head9Axis`). */
export type HeadTurnConfig = Readonly<{
  version: 1;
  /** The deformer tree, when the rig keeps it here rather than at the top level. */
  deformers?: readonly Head9AxisDeformer[];
  /**
   * How much of the renderer's built-in head parallax stays on while the deformers run: 1 keeps
   * all of it (also the value when the rig says nothing), 0 leaves the turning to the deformers.
   */
  parallaxScale: number;
}>;

/**
 * Whether the head deformers run: the rig has to have some, and the viewer's switch (on unless
 * turned off) has to allow it.
 */
export function headTurnOn(
  switchedOn: boolean | undefined,
  rig: { readonly head9Axis: boolean } | null | undefined
): boolean {
  return switchedOn !== false && rig?.head9Axis === true;
}

/** A head angle as a fraction of its 30 degrees, held to -1..1; not a number counts as 0. */
function unitTurn(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(-1, v)) : 0;
}

/**
 * The offsets an old rig's poses give at a head angle (`turn`, `tilt`: -1 to 1), written to
 * outDx / outDy; `zeros` is a grid of zeros as long as the poses. Returns whether anything moved.
 *
 * The angle falls in one quarter of the pose square. Its corners are the centre pose, the side
 * pose, the up or down pose and the diagonal one, mixed by how far the angle is along each axis.
 * A missing pose is all zeros, except the diagonal: without it the side and the up/down offsets
 * simply add.
 *
 * This is the reference the keyform conversion is tested against, so it is kept exact.
 */
export function interpolateHead9AxisGridNInto(
  poses: Head9AxisGridSet,
  turn: number,
  tilt: number,
  outDx: Float32Array,
  outDy: Float32Array,
  zeros: Float32Array
): boolean {
  const x = unitTurn(turn);
  const y = unitTurn(tilt);
  const toLeft = x < 0;
  const toDown = y < 0;
  const far = toLeft ? -x : x;
  const high = toDown ? -y : y;
  const centre = poses.center;
  const side = toLeft ? poses.left : poses.right;
  const upDown = toDown ? poses.down : poses.up;
  const diagonal = toDown
    ? toLeft
      ? poses.downLeft
      : poses.downRight
    : toLeft
      ? poses.upLeft
      : poses.upRight;

  // Weights of the centre, side and up/down poses, and of the diagonal one when the rig has it.
  const wCentre = diagonal ? (1 - far) * (1 - high) : 1 - far - high;
  const wSide = diagonal ? far * (1 - high) : far;
  const wUpDown = diagonal ? (1 - far) * high : high;
  const wDiagonal = far * high;

  let moved = false;
  const outs = [outDx, outDy];
  for (let c = 0; c < 2; c++) {
    const out = outs[c];
    const from = (pose: Head9AxisGridPose | undefined): ArrayLike<number> =>
      pose ? (c === 0 ? pose.dx : pose.dy) : zeros;
    const a = from(centre);
    const b = from(side);
    const d = from(upDown);
    const e = diagonal ? from(diagonal) : null;
    for (let i = 0; i < zeros.length; i++) {
      let v = a[i] * wCentre + b[i] * wSide + d[i] * wUpDown;
      if (e) v += e[i] * wDiagonal;
      out[i] = v;
      if (v > 1e-5 || v < -1e-5) moved = true;
    }
  }
  return moved;
}
