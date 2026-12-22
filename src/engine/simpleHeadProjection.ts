import type { RigManifest } from '../types/live2d.ts';
import { Role, type RigRole } from './rigRoles.ts';

/** Maximum yaw rotation angle (radians) at full head turn (`|yaw| = 1`). */
export const SIMPLE_HEAD_TURN_RAD = 0.5;
/** Quadratic dome depth coefficient `c_z` in `z(u) = -c_z * u^2 / (1 + s_z * u^2)`. */
const DOME_CURVATURE = 0.5;
/** Saturation coefficient `s_z` keeping `|z'(u)| <= 3*sqrt(3)/8` globally on all of R. */
const DOME_SATURATION = 0.25;
/** Eye-span clamp matching `prepareFrameKinematics`. */
const MIN_EYE_SPAN = 40;
const MAX_EYE_SPAN = 120;
const DEFAULT_EYE_SPAN = 72;

/** Vertical pitch travel in eye spans at `z_L = 0`, plus depth and curve terms. */
const PITCH_SHIFT_BASE = 0.14;
const PITCH_SHIFT_DEPTH = 0.08;
const PITCH_CURVE_COEFF = 0.045;

/**
 * Shared bounded layer depths (in eye spans) for non-`faceTurn` rigs.
 *
 * Stacked facial features share a single plane (`+0.24`) so eyes, lashes,
 * brows, mouth layers, glasses, and head props maintain 0.00 px inter-layer
 * drift at every yaw/pitch angle.
 */
export function simpleHeadLayerDepth(role: RigRole): number {
  switch (role) {
    case Role.EYE_SCLERA:
    case Role.EYE_IRIS:
    case Role.EYE_PUPIL:
    case Role.EYE_HIGHLIGHT_MAIN:
    case Role.EYE_HIGHLIGHT_SUB:
    case Role.EYE_STARRY:
    case Role.EYE_LASHES_UPPER:
    case Role.EYE_LASHES_LOWER:
    case Role.EYE_CREASE:
    case Role.EYE_CLOSED:
    case Role.EYE_GENERIC:
    case Role.BROW:
    case Role.MOUTH_CLOSED:
    case Role.MOUTH_POUT:
    case Role.MOUTH_CAVITY:
    case Role.MOUTH_TEETH:
    case Role.MOUTH_TONGUE:
    case Role.MOUTH_TONGUE_OUT:
    case Role.MOUTH_GENERIC:
    case Role.GLASSES:
    case Role.PROP_HEAD:
      return 0.24;
    case Role.NOSE:
      return 0.3;
    case Role.HAIR_BANGS:
    case Role.MAID_HEADDRESS:
    case Role.AHOGE:
      return 0.18;
    case Role.HAIR_SIDE:
      return 0.12;
    case Role.CAT_EAR:
    case Role.HEAD_FIN:
    case Role.EAR:
    case Role.BUTTERFLY:
      return -0.06;
    case Role.BACK_HAIR_WARP:
    case Role.HAIR_BACK_STRAND:
    case Role.TWINTAIL:
      return -0.08;
    case Role.FACE_BASE:
    case Role.FACE_EXTRA:
    case Role.BLUSH:
    case Role.FALLBACK_HEAD:
    case Role.PENDANT:
    default:
      return 0;
  }
}

let cachedSpanDx = NaN;
let cachedSpanDy = NaN;
let cachedSpanValue = DEFAULT_EYE_SPAN;

/** Clamped eye span (px) used to normalize non-`faceTurn` head projection. */
export function resolveSimpleHeadSpan(
  manifest: Pick<RigManifest, 'eyeLCenter' | 'eyeRCenter'> | null | undefined
): number {
  if (!manifest) return DEFAULT_EYE_SPAN;
  const dx = manifest.eyeLCenter[0] - manifest.eyeRCenter[0];
  const dy = manifest.eyeLCenter[1] - manifest.eyeRCenter[1];
  if (dx === cachedSpanDx && dy === cachedSpanDy) return cachedSpanValue;
  const span = Math.sqrt(dx * dx + dy * dy);
  const clamped =
    !Number.isFinite(span) || span <= 0
      ? DEFAULT_EYE_SPAN
      : span < MIN_EYE_SPAN
        ? MIN_EYE_SPAN
        : span > MAX_EYE_SPAN
          ? MAX_EYE_SPAN
          : span;
  cachedSpanDx = dx;
  cachedSpanDy = dy;
  cachedSpanValue = clamped;
  return clamped;
}

/**
 * Projects a rest-space head point `(x, y)` in eye-span coordinates relative to
 * `(x0, y0)` using a globally monotonic C∞ dome surface. Writes into `out`.
 */
/** Clamps a normalized head angle to `[-1, 1]`, treating non-finite inputs as `0`. */
export function clampSimpleHeadAngle(v: number): number {
  const safe = Number.isFinite(v) ? v : 0;
  return safe < -1 ? -1 : safe > 1 ? 1 : safe;
}

/**
 * Projects a rest-space head point `(x, y)` using frame-hoisted `span`, `cosAngle`,
 * `sinAngle`, and `clampedPitch`. Arithmetic order matches `projectSimpleHeadPoint`.
 */
export function projectSimpleHeadPointPrecomputed(
  x: number,
  y: number,
  x0: number,
  y0: number,
  span: number,
  cosAngle: number,
  sinAngle: number,
  clampedPitch: number,
  depthZ: number,
  out: [number, number] | Float32Array
): void {
  const u = (x - x0) / span;
  const v = (y - y0) / span;
  const u2 = u * u;
  const invDenom = 1 / (1 + DOME_SATURATION * u2);
  const z = -DOME_CURVATURE * u2 * invDenom;
  const uPrime = u * cosAngle + (z + depthZ) * sinAngle;
  const vPrime =
    v -
    clampedPitch * (PITCH_SHIFT_BASE + PITCH_SHIFT_DEPTH * depthZ) +
    clampedPitch * PITCH_CURVE_COEFF * u2 * invDenom;
  out[0] = x0 + uPrime * span;
  out[1] = y0 + vPrime * span;
}

export function projectSimpleHeadPoint(
  x: number,
  y: number,
  x0: number,
  y0: number,
  span: number,
  yaw: number,
  pitch: number,
  depthZ: number,
  out: [number, number] | Float32Array
): void {
  const clampedYaw = clampSimpleHeadAngle(yaw);
  const clampedPitch = clampSimpleHeadAngle(pitch);
  const angle = SIMPLE_HEAD_TURN_RAD * clampedYaw;
  projectSimpleHeadPointPrecomputed(
    x,
    y,
    x0,
    y0,
    span,
    Math.cos(angle),
    Math.sin(angle),
    clampedPitch,
    depthZ,
    out
  );
}
