/**
 * Left/right mirroring of deformer keyforms: write one side, get the other.
 *
 * Under a mirror (flip across a vertical line):
 * - some parameters change sign: head turn X, head tilt Z, body turn/tilt, gaze X, sideways
 *   sways (MIRROR_NEGATE);
 * - left/right pairs swap: ParamEyeLOpen <-> ParamEyeROpen, brows, arms (mirrorParam);
 * - everything else (nod, mouth open, ...) stays.
 * A keyform mirrors by flipping its lattice columns and negating the x deltas (rotation
 * deformers: negate the angle and the origin's x offset).
 *
 * Two uses:
 * - mirrorKeyforms: a deformer built from another one (eye_L from eye_R);
 * - fillSelfMirror: one symmetric deformer where only one side was written (turn right ->
 *   turn left). Forms written on both sides are kept (per-form override).
 */
import { extraMirrorChannels } from '../characters/options.ts';
import { keyformCount, keyformIndex, type KeyformPose, type RigKeyforms } from './keyforms.ts';

/** Parameters whose value changes sign under a left/right mirror. */
export const MIRROR_NEGATE: ReadonlySet<string> = new Set([
  'ParamAngleX',
  'ParamAngleZ',
  'ParamBodyAngleX',
  'ParamBodyAngleZ',
  'ParamBodyPosX',
  'ParamEyeBallX',
  'ParamMouthX',
  'ParamHairFront',
  'ParamHairSide1',
  'ParamHairSide2',
  'ParamHairBack1',
  'ParamHairBack2',
  'ParamHairBackOut1',
  'ParamHairBackOut2',
  'ParamAhoge',
  'ParamSkirtSway',
  'ParamSkirtSway2',
  'ParamRibbonSway',
  ...extraMirrorChannels,
  'ParamTailSway',
  'ParamBustX',
  'ParamEyeJellyX',
]);

const SIDE_PAIR = /^Param(Eye|Brow|Arm)([LR])(.*)$/;

/** The parameter a mirror maps `id` to (L <-> R pairs), or `id` itself. */
export function mirrorParam(id: string): string {
  const m = SIDE_PAIR.exec(id);
  if (!m) return id;
  return `Param${m[1]}${m[2] === 'L' ? 'R' : 'L'}${m[3]}`;
}

/** Mirrors one keyform on a (cols x rows) lattice: columns flip, x deltas negate. */
export function mirrorPose(
  pose: KeyformPose,
  cols: number,
  rows: number,
  rotation: boolean,
  /** Evaluation lattice [cols, rows] that a control form's detail indices refer to. */
  detailLattice?: readonly [number, number]
): KeyformPose {
  if (rotation) {
    return {
      dx: [(pose.dx[0] ?? 0) === 0 ? 0 : -pose.dx[0]],
      dy: [pose.dy[0] ?? 0],
      ...(pose.angle !== undefined ? { angle: pose.angle === 0 ? 0 : -pose.angle } : {}),
      ...(pose.scale !== undefined ? { scale: pose.scale } : {}),
    };
  }
  const dx = new Array<number>(pose.dx.length);
  const dy = new Array<number>(pose.dy.length);
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const src = r * (cols + 1) + (cols - c);
      const dst = r * (cols + 1) + c;
      dx[dst] = pose.dx[src] === 0 ? 0 : -pose.dx[src];
      dy[dst] = pose.dy[src];
    }
  }
  if (pose.detail && detailLattice) {
    const lc = detailLattice[0];
    return {
      dx,
      dy,
      detail: {
        idx: pose.detail.idx.map((p) => {
          const r = Math.floor(p / (lc + 1));
          return r * (lc + 1) + (lc - (p - r * (lc + 1)));
        }),
        dx: pose.detail.dx.map((v) => (v === 0 ? 0 : -v)),
        dy: [...pose.detail.dy],
      },
    };
  }
  return { dx, dy };
}

function decode(sizes: readonly number[], index: number): number[] {
  const out: number[] = [];
  let r = index;
  for (const n of sizes) {
    out.push(r % n);
    r = Math.floor(r / n);
  }
  return out;
}

/**
 * The keyform grid of the mirror image of a deformer: axes map to their mirror parameters,
 * sign-flipping axes get negated (and re-sorted) keys, and every form is mirrored.
 */
export function mirrorKeyforms(
  kf: RigKeyforms,
  cols: number,
  rows: number,
  rotation: boolean,
  defaultOf: (param: string) => number,
  detailLattice?: readonly [number, number]
): RigKeyforms {
  const axes = kf.axes.map(mirrorParam);
  const negate = kf.axes.map((a) => MIRROR_NEGATE.has(a));
  const keys = kf.keys.map((k, a) =>
    negate[a] ? k.map((v) => (v === 0 ? 0 : -v)).sort((p, q) => p - q) : [...k]
  );
  const sizes = keys.map((k) => k.length);
  const forms: (KeyformPose | null)[] = new Array(keyformCount(keys)).fill(null);
  const srcSizes = kf.keys.map((k) => k.length);
  for (let i = 0; i < forms.length; i++) {
    const idx = decode(sizes, i);
    const srcIdx = idx.map((j, a) => (negate[a] ? srcSizes[a] - 1 - j : j));
    const src = kf.forms[keyformIndex(srcSizes, srcIdx)];
    forms[i] = src ? mirrorPose(src, cols, rows, rotation, detailLattice) : null;
  }
  return {
    axes,
    keys,
    defaults: axes.map(defaultOf),
    forms,
    ...(kf.interpolation ? { interpolation: kf.interpolation } : {}),
  };
}

/**
 * Fills omitted forms of a symmetric deformer from their mirror counterparts (turn left from
 * turn right). Every axis must map to itself (no L/R pair axes), and keys on sign-flipping axes
 * must be symmetric around 0. Written forms are never replaced.
 * Returns the filled grid, or an error message.
 */
export function fillSelfMirror(
  kf: RigKeyforms,
  cols: number,
  rows: number,
  rotation: boolean,
  detailLattice?: readonly [number, number]
): { keyforms: RigKeyforms; filled: number } | { error: string } {
  for (let a = 0; a < kf.axes.length; a++) {
    if (mirrorParam(kf.axes[a]) !== kf.axes[a]) {
      return {
        error: `axis "${kf.axes[a]}" mirrors to "${mirrorParam(kf.axes[a])}", so this deformer cannot mirror itself; use mirrorOf on its other-side twin`,
      };
    }
    if (MIRROR_NEGATE.has(kf.axes[a])) {
      const k = kf.keys[a];
      for (const v of k) {
        if (!k.includes(v === 0 ? 0 : -v)) {
          return {
            error: `keys of "${kf.axes[a]}" must be symmetric around 0 to mirror (missing ${-v} for ${v})`,
          };
        }
      }
    }
  }
  const sizes = kf.keys.map((k) => k.length);
  const forms = [...kf.forms];
  let filled = 0;
  for (let i = 0; i < forms.length; i++) {
    if (forms[i]) continue;
    const idx = decode(sizes, i);
    const m = idx.map((j, a) =>
      MIRROR_NEGATE.has(kf.axes[a])
        ? kf.keys[a].indexOf(kf.keys[a][j] === 0 ? 0 : -kf.keys[a][j])
        : j
    );
    const src = kf.forms[keyformIndex(sizes, m)];
    if (src && keyformIndex(sizes, m) !== i) {
      forms[i] = mirrorPose(src, cols, rows, rotation, detailLattice);
      filled++;
    }
  }
  return { keyforms: { ...kf, forms }, filled };
}
