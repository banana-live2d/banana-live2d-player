/**
 * Small mouth and nose movements on top of open / wide / pucker: lips pressed together, a shrug
 * of the chin, the upper lip lifting, the lower lip dropping, and a wrinkled nose.
 *
 * `MouthDetail.set` takes the frame's parameter values once; the renderer then asks it per layer
 * and per vertex. With all five fine parameters at 0 every answer is exactly what the plain
 * mouth gives, so characters that never use them draw as before.
 */

import type { RigJawMeshConfig } from '../characters/types.ts';
import type { PartRect } from '../types/live2d.ts';
import { angleFade, type PartAngleFade } from './angleFade.ts';
import { isDrawn } from './bangsLayers.ts';
import { evalBezierPath1D } from './bezierWarp.ts';

const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
const unit = (v: number): number => (Number.isFinite(v) ? (v <= 0 ? 0 : v >= 1 ? 1 : v) : 0);
const clamp02 = (v: number): number => (Number.isFinite(v) ? (v <= 0 ? 0 : v >= 2 ? 2 : v) : 0);
/** 0 on the near side of `from`, 1 past `to`, eased in between; the two may run either way. */
const smoothstep01 = (from: number, to: number, x: number): number => {
  const t = unit((x - from) / (to - from || 1e-6));
  return t * t * (3 - 2 * t);
};

const MOUTH_OPEN_BLEND_START = 0.03;
export const MOUTH_OPEN_BLEND_END = 0.14;
export const DEFAULT_JAW_DROP_PX = 5.8;
const JAW_FUNNEL_WEIGHT = 0.24;
const JAW_LOWER_DOWN_WEIGHT = 2.4 / DEFAULT_JAW_DROP_PX;
const JAW_SHRUG_WEIGHT = 2.2 / DEFAULT_JAW_DROP_PX;
const JAW_HOLD = 0.35;
const JAW_FADE_END = 1.6;

export interface MouthPoutPartLike {
  readonly meta: {
    readonly visible: boolean;
    readonly opacity: number;
    readonly angleOpacity?: PartAngleFade;
    readonly clipBy?: string;
    readonly clipInvert?: boolean;
  };
}

/**
 * Smooth closed-to-open mouth transition factor (`0` at rest `<= 0.03`, `1` at `>= 0.14`).
 * Widened from legacy `0.10..0.16` while staying strictly `0` across webcam (`0.04`) and
 * iPhone (`0.055`) jaw deadzones.
 */
export function computeMouthOpenAlpha(mouthOpen: number): number {
  return smoothstep01(MOUTH_OPEN_BLEND_START, MOUTH_OPEN_BLEND_END, clamp02(mouthOpen));
}

/**
 * How much of the open mouth cavity a visible `mouth_pout` replaces at the current head pose.
 * Accounts for `visible`, `opacity`, `angleOpacity` (evaluated at `(0, 0)` when head turn is off),
 * and non-inverted `clipBy` mask availability so a faded or clipped pout never leaves an empty hole.
 */
export function mouthPoutCoverage(
  mouthPoutParts: readonly MouthPoutPartLike[],
  angleX = 0,
  angleY = 0,
  turnOn = true,
  canClip?: (id: string) => boolean
): number {
  let coverage = 0;
  for (let i = 0; i < mouthPoutParts.length; i++) {
    const { meta } = mouthPoutParts[i];
    if (!meta.visible) continue;
    if (meta.clipBy && !meta.clipInvert && canClip && !canClip(meta.clipBy)) continue;
    const fade = meta.angleOpacity
      ? angleFade(meta.angleOpacity, turnOn ? angleX : 0, turnOn ? angleY : 0)
      : 1;
    if (!isDrawn(meta.opacity * fade)) continue;
    if (fade === 1) return 1;
    coverage = Math.max(coverage, fade);
  }
  return coverage;
}

/**
 * Smooth rounded-vowel (O/U) shaping weight in `[0, 1]`.
 * Strictly `0` for REST/A/I/E (`max(funnel, pucker) <= 0.15`), ramping smoothly to `1` on O/U.
 */
export function computeRoundedVowelAmount(
  mouthFunnel: number,
  mouthPucker: number,
  fallbackWeight: number | boolean = 1
): number {
  const driver = Math.max(unit(mouthFunnel), unit(mouthPucker));
  return smoothstep01(0.15, 0.72, driver) * unit(Number(fallbackWeight));
}

/**
 * Blends horizontal open-mouth scale smoothly into an O/U oval width (`>= 0.56`) on single-topology
 * rigs lacking full `mouth_pout` coverage, staying bit-identical whenever `roundness <= 0`.
 */
export function computeRoundedMouthScaleX(
  baseScaleX: number,
  mouthForm: number,
  mouthFunnel: number,
  mouthPucker: number,
  fineRoundedDelta: number,
  fallbackWeight: number | boolean
): number {
  const safeBaseX = Number.isFinite(baseScaleX) ? baseScaleX : 0.86;
  const roundness = computeRoundedVowelAmount(mouthFunnel, mouthPucker, fallbackWeight);
  if (roundness <= 0) return safeBaseX;
  const form = Number.isFinite(mouthForm) ? clamp(mouthForm, -1, 1) : 0;
  const funnel = unit(mouthFunnel);
  const pucker = unit(mouthPucker);
  const fine = Number.isFinite(fineRoundedDelta) ? fineRoundedDelta : 0;
  const roundedTargetX = Math.max(0.56, 0.78 - pucker * 0.18 - funnel * 0.04 + form * 0.06 + fine);
  return safeBaseX + (roundedTargetX - safeBaseX) * roundness;
}

/**
 * Moderates open-mouth vertical scale during single-topology rounded vowels so O/U read as balanced
 * ovals rather than tall slits, staying bit-identical whenever `roundness <= 0`.
 */
export function computeRoundedMouthScaleY(
  baseScaleY: number,
  mouthFunnel: number,
  mouthPucker: number,
  fallbackWeight: number | boolean
): number {
  const safeBaseY = Number.isFinite(baseScaleY) ? baseScaleY : 0.24;
  const roundness = computeRoundedVowelAmount(mouthFunnel, mouthPucker, fallbackWeight);
  if (roundness <= 0) return safeBaseY;
  const funnel = unit(mouthFunnel);
  const pucker = unit(mouthPucker);
  return safeBaseY * (1 - roundness * (0.14 * funnel + 0.04 * pucker));
}

/**
 * Zero-GC per-vertex rounded-vowel contour shaping for single-topology open mouths.
 * Writes `[localScaleX, localScaleY, formLiftDamp]` into `out` (length >= 3):
 * - Gently widens the vertical midline (`v = 0.5`) and tapers top/bottom edges (`v = 0, 1`).
 * - Tucks horizontal corners (`u = 0, 1`) toward the vertical midline into a smooth O/U oval.
 * - Damps negative `mouthForm` corner droop during rounded vowels so corners do not pinch into a V.
 * Strictly `[scaleX, scaleY, 1]` whenever `roundness <= 0`.
 */
export function computeRoundedVowelLocalScales(
  scaleX: number,
  scaleY: number,
  mouthForm: number,
  u: number,
  v: number,
  roundness: number,
  out: Float64Array | [number, number, number]
): Float64Array | [number, number, number] {
  const r = unit(roundness);
  if (r <= 0) {
    out[0] = scaleX;
    out[1] = scaleY;
    out[2] = 1;
    return out;
  }
  const uc = 2 * unit(u) - 1;
  const vc = 2 * unit(v) - 1;
  const cornerFactor = uc * uc;
  const midBand = 1 - vc * vc;
  const form = Number.isFinite(mouthForm) ? clamp(mouthForm, -1, 1) : 0;

  out[0] = scaleX * (1 + r * 0.14 * (midBand - 0.5));
  out[1] = scaleY * (1 - r * 0.26 * cornerFactor);
  out[2] = form < 0 ? 1 - r * 0.72 : 1 - r * 0.35;
  return out;
}

/**
 * Safe corner-lift amplitude (px) for `mouthShapeInPlace`. Preserves exact `4.2 * pxScale`
 * everywhere except tiny mouths under extreme frown + near-closed compression, preventing row fold.
 */
export function computeSafeMouthCornerLiftPx(
  mouthForm: number,
  boundsHeight: number,
  localScaleY: number,
  formLiftDamp: number,
  pxScale = 1
): number {
  const base = 4.2 * pxScale * formLiftDamp;
  if (mouthForm >= 0 || !Number.isFinite(boundsHeight) || boundsHeight <= 0) {
    return base;
  }
  const safeMax = Math.max(0, boundsHeight * Math.max(0, localScaleY) * 1.1);
  return base < safeMax ? base : safeMax;
}

/**
 * Normalized jaw drive scalar coupling mouth open, funnel (O/U), lower-lip drop, and lip shrug.
 * Strictly `0` at rest; matches legacy `5.8 / 2.4 / -2.2` weights when multiplied by `DEFAULT_JAW_DROP_PX`.
 */
export function computeJawDrive(
  mouthOpen: number,
  mouthFunnel: number,
  mouthLowerDown: number,
  mouthShrug: number
): number {
  const open = clamp02(mouthOpen);
  const funnel = clamp02(mouthFunnel);
  const lowerDown = clamp02(mouthLowerDown);
  const shrug = clamp02(mouthShrug);
  const raw =
    open +
    funnel * JAW_FUNNEL_WEIGHT +
    lowerDown * JAW_LOWER_DOWN_WEIGHT -
    shrug * JAW_SHRUG_WEIGHT;
  return raw === 0 ? 0 : clamp(raw, -0.45, 1.35);
}

/** Effective chin bottom Y in canvas px, preserving v0.10.0 optional `jawMesh.bottomY` fallback. */
export function resolveJawMeshBottomY(jawMesh: RigJawMeshConfig): number {
  return jawMesh.bottomY ?? jawMesh.pivotY + jawMesh.width * 0.75;
}

/** Shared rest-space grid samples for jaw layers so narrow fields always hit mesh vertices. */
export function jawMeshSamples(
  mesh: RigJawMeshConfig,
  centerX: number
): { x: number[]; y: number[] } {
  const bottomY = resolveJawMeshBottomY(mesh);
  const span = Math.max(1, bottomY - mesh.pivotY);
  const x = Array.from({ length: 11 }, (_, i) => centerX + ((i - 5) * mesh.width) / 10);
  const y = Array.from({ length: 6 }, (_, i) => mesh.pivotY + (i * span) / 5);
  for (let i = 0; i <= 5; i++) {
    y.push(bottomY + span * (JAW_HOLD + ((JAW_FADE_END - JAW_HOLD) * i) / 5));
  }
  return { x, y };
}

/**
 * Effective jaw displacement (canvas px) for declarative `jawMesh`, capped against vertical span
 * and horizontal turn shear so neither shrug nor narrow fields invert mesh triangles.
 */
export function computeEffectiveJawMeshDropPx(
  jawMesh: RigJawMeshConfig,
  jawDrive: number,
  turn = 0
): number {
  if (
    !Number.isFinite(jawDrive) ||
    jawDrive === 0 ||
    !Number.isFinite(jawMesh.dropPx) ||
    jawMesh.dropPx <= 0 ||
    !Number.isFinite(jawMesh.width) ||
    jawMesh.width <= 0
  ) {
    return 0;
  }
  const bottomY = resolveJawMeshBottomY(jawMesh);
  const span = Math.max(1, bottomY - jawMesh.pivotY);
  const raw = jawMesh.dropPx * jawDrive;
  // Max smoothstep derivative in [pivotY, bottomY] is 1.5 / span, and in the below-chin fade band
  // (length 1.25 * span) is 1.2 / span. Clamping to [-0.5 * span, 0.75 * span] guarantees dy'/dy > 0.
  const drop = clamp(raw, -span * 0.5, span * 0.75);
  const safeTurn = Number.isFinite(turn) ? turn : 0;
  // Smoothly bound turn-scaled horizontal slope to 1/2 while keeping full travel head-on.
  return safeTurn === 0 ? drop : drop / Math.hypot(1, (6 * drop * safeTurn) / jawMesh.width);
}

/**
 * Canvas-space vertical jaw displacement for rest point `(x, y)` under declarative `jawMesh`.
 * Shared across `FACE_BASE`, `FACE_EXTRA`, `faceRestToLiveInPlace`, `NECK_SHADOW`, and `neckJoin`,
 * with a smooth below-chin hold + fade taper past `bottomY` instead of clamping `ty = 1` forever.
 */
export function evalJawMeshDeltaY(
  x: number,
  y: number,
  centerX: number,
  jawMesh: RigJawMeshConfig,
  effectiveDropPx: number
): number {
  if (
    !Number.isFinite(effectiveDropPx) ||
    effectiveDropPx === 0 ||
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(centerX)
  ) {
    return 0;
  }
  if (y <= jawMesh.pivotY) return 0;

  const halfW = jawMesh.width * 0.5;
  if (halfW <= 0) return 0;
  const nx = Math.abs(x - centerX) / halfW;
  if (nx >= 1) return 0;
  const hx = smoothstep01(1, 0, nx);

  const bottomY = resolveJawMeshBottomY(jawMesh);
  const span = Math.max(1, bottomY - jawMesh.pivotY);
  let vy: number;
  if (y <= bottomY) {
    vy = smoothstep01(0, 1, (y - jawMesh.pivotY) / span);
  } else {
    const below = y - bottomY;
    const hold = span * JAW_HOLD;
    const fadeEnd = span * JAW_FADE_END;
    if (below <= hold) {
      vy = 1;
    } else if (below >= fadeEnd) {
      return 0;
    } else {
      vy = smoothstep01(fadeEnd, hold, below);
    }
  }
  return effectiveDropPx * vy * hx;
}

/**
 * Default `faceWarpDy[13..14]` cubic Bezier jaw drop at canvas rest point `(x, y)` relative to
 * `face_base` bounds (`v^3 * 3 * u * (1 - u) * jawDropPx`), with a non-inverting below-chin taper
 * so `FACE_EXTRA` and `NECK_SHADOW` move in lockstep with `FACE_BASE` when `jawMesh` is omitted.
 */
export function evalDefaultFaceExtraJawDeltaY(
  x: number,
  y: number,
  faceBaseBounds: PartRect,
  jawDropPx: number
): number {
  if (
    !Number.isFinite(jawDropPx) ||
    jawDropPx === 0 ||
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(faceBaseBounds.x) ||
    !Number.isFinite(faceBaseBounds.y) ||
    !Number.isFinite(faceBaseBounds.w) ||
    !Number.isFinite(faceBaseBounds.h) ||
    faceBaseBounds.w <= 0 ||
    faceBaseBounds.h <= 0
  ) {
    return 0;
  }
  const u = (x - faceBaseBounds.x) / faceBaseBounds.w;
  if (u <= 0 || u >= 1) return 0;
  const v = (y - faceBaseBounds.y) / faceBaseBounds.h;
  if (v <= 0) return 0;

  let bv3: number;
  if (v <= 1) {
    bv3 = v * v * v;
  } else {
    const belowPx = y - (faceBaseBounds.y + faceBaseBounds.h);
    const holdPx = faceBaseBounds.h * 0.12;
    const fadeLenPx = Math.max(faceBaseBounds.h * 0.45, Math.abs(jawDropPx) * 2.0);
    if (belowPx <= holdPx) {
      bv3 = 1;
    } else if (belowPx >= holdPx + fadeLenPx) {
      return 0;
    } else {
      bv3 = smoothstep01(holdPx + fadeLenPx, holdPx, belowPx);
    }
  }
  return bv3 * 3 * u * (1 - u) * jawDropPx;
}

/**
 * Blend weight (0..1) for switching from the open mouth cavity to a dedicated `mouth_pout` layer
 * on U/O vowels. Returns 0 when the rig has no visible `mouth_pout` layer so U/O vowels never
 * fade the cavity out into nothing.
 */
export function computePoutBlend(
  poutDriver: number,
  poutKeep: number,
  hasVisiblePout: boolean
): number {
  if (!hasVisiblePout || !Number.isFinite(poutDriver) || !Number.isFinite(poutKeep)) return 0;
  const x = Math.max(0, Math.min(1, (poutDriver - 0.36) / (0.5 - 0.36)));
  const smooth = x * x * (3 - 2 * x);
  return smooth * unit(poutKeep);
}

/**
 * Horizontal mouth scale for open mouth layers. When a rig lacks a visible `mouth_pout`
 * layer, simultaneous funnel + pucker + negative mouthForm would otherwise pinch the single-
 * topology mouth cavity down to a ~0.16 slit; enforce a round O/U floor (0.44) in that case,
 * and a 0.25 non-inversion safety floor otherwise.
 */
export function computeMouthScaleX(
  mouthForm: number,
  mouthFunnel: number,
  mouthPucker: number,
  fineDelta: number,
  hasVisiblePout: boolean
): number {
  const raw = 0.86 + mouthForm * 0.28 - mouthFunnel * 0.32 - mouthPucker * 0.38 + fineDelta;
  const minScale = hasVisiblePout ? 0.25 : 0.44;
  if (!Number.isFinite(raw)) return Math.max(minScale, Math.min(1.45, 0.86));
  return Math.max(minScale, Math.min(1.45, raw));
}

export class MouthDetail {
  /** The four fine values this frame, each in [0, 2] (supporting mouth profile gains up to 2). */
  press = 0;
  shrug = 0;
  upperUp = 0;
  lowerDown = 0;

  /** Opacity multiplier for the cavity and tongue: dimmer behind pressed lips. */
  cavityAlpha = 1;
  /** Opacity multiplier for the teeth. */
  teethAlpha = 1;
  /** Vertical scale of the open mouth. Always positive, so the mesh never turns inside out. */
  heightScale = 1;
  /** Whether shrug or lip parting moves cavity vertices this frame. */
  shifts = false;

  set(
    mouthOpen: number,
    mouthFunnel: number,
    mouthPucker: number,
    mouthPress: number,
    mouthShrug: number,
    mouthUpperUp: number,
    mouthLowerDown: number
  ): this {
    const open = clamp02(mouthOpen);
    const funnel = clamp02(mouthFunnel);
    const pucker = clamp02(mouthPucker);
    const press = (this.press = clamp02(mouthPress));
    const shrug = (this.shrug = clamp02(mouthShrug));
    const upperUp = (this.upperUp = clamp02(mouthUpperUp));
    const lowerDown = (this.lowerDown = clamp02(mouthLowerDown));

    this.cavityAlpha = 1 - press * 0.35;

    // Teeth: hidden behind a pucker, shown more by a lifted upper lip, less by pressed lips.
    const plainTeeth = Math.max(0.18, 1 - pucker * 0.65 - funnel * 0.35);
    this.teethAlpha =
      press === 0 && upperUp === 0
        ? plainTeeth
        : Math.max(0.08, Math.min(1, plainTeeth + upperUp * 0.45) * (1 - press * 0.55));

    // Height: parting lips add to it; pressing multiplies it down, which cannot reach zero.
    const plainHeight = Math.max(0.05, 0.24 + open * 0.92 + funnel * 0.24 - pucker * 0.16);
    this.heightScale =
      press === 0 && upperUp === 0 && lowerDown === 0
        ? plainHeight
        : (plainHeight + upperUp * 0.12 + lowerDown * 0.16) * (1 - press * 0.28);

    this.shifts = shrug !== 0 || upperUp !== 0 || lowerDown !== 0;
    return this;
  }

  /**
   * How far down (rig px) a cavity vertex moves, at (u, v) across and down the mouth box. The
   * upper lip lifts the top edge, the lower lip drops the bottom edge, both most at the centre;
   * a shrug lifts the whole mouth. Never decreases with v, so rows cannot cross.
   */
  /**
   * The four values weighed into one number: how much they change some measure of the mouth
   * (a width, a height, a drop). Each weight is that measure's change at a value of 1.
   */
  weigh(press: number, shrug: number, upperUp: number, lowerDown: number): number {
    return (
      this.press * press + this.shrug * shrug + this.upperUp * upperUp + this.lowerDown * lowerDown
    );
  }

  /** What pressed lips leave of a height or an alpha: 1 at rest, 1 - amount when fully pressed. */
  pressed(amount: number): number {
    return 1 - this.press * amount;
  }

  /**
   * Vertical shift of a lip point at height v (0 top, 1 bottom), in pixels at a value of 1:
   * a shrug lifts the whole mouth, the upper lip lifts its top, the lower lip drops its bottom.
   */
  lipShiftY(v: number, shrug: number, upperUp: number, lowerDown: number): number {
    return -this.shrug * shrug - this.upperUp * upperUp * (1 - v) + this.lowerDown * lowerDown * v;
  }

  cavityShiftY(u: number, v: number): number {
    if (!this.shifts || !Number.isFinite(u) || !Number.isFinite(v)) return 0;
    const centre = evalBezierPath1D(u, 0.15, 1.0, 1.0, 0.15);
    return (
      -this.upperUp * 4.6 * centre * (1 - v) +
      this.lowerDown * 5.0 * centre * v -
      this.shrug * 3.2 * (0.4 + 0.6 * centre)
    );
  }
}

/** How far a full nose wrinkle lifts the nose, in rig px. */
export const NOSE_WRINKLE_LIFT = 3.2;

/** Vertical move of the nose for ParamNoseSneer (negative is up), for layers that follow its tip. */
export function noseWrinkleLiftY(noseSneer: number): number {
  const s = unit(noseSneer);
  return s <= 0 ? 0 : -s * NOSE_WRINKLE_LIFT;
}

/** A nose vertex under ParamNoseSneer: wider, shorter and lifted about the centre of its box. */
export function wrinkleNoseInto(
  x: number,
  y: number,
  boxCentreX: number,
  boxCentreY: number,
  noseSneer: number,
  out: Float32Array | [number, number]
): void {
  const s = unit(noseSneer);
  if (s <= 0) {
    out[0] = x;
    out[1] = y;
    return;
  }
  out[0] = boxCentreX + (x - boxCentreX) * (1 + s * 0.1);
  out[1] = boxCentreY + (y - boxCentreY) * (1 - s * 0.18) - s * NOSE_WRINKLE_LIFT;
}
