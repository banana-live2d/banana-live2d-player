import {
  PARAM_DEFINITIONS,
  type CharacterRenderConfig,
  type Live2DPartMeta,
  type ParamId,
  type ParamValues,
  type PartGrip,
  type PartRect,
  type RenderOptions,
  type RigManifest,
} from '../types/live2d.ts';
import type { RigBustConfig, EyeGazeConfig, RigJawMeshConfig } from '../characters/types.ts';
import { castProjection, lightReach } from './castLight.ts';
import { resolveCanvasPixelCoords } from './canvasCoords.ts';
import {
  DEFAULT_JAW_DROP_PX,
  MOUTH_OPEN_BLEND_END,
  MouthDetail,
  computeEffectiveJawMeshDropPx,
  computeJawDrive,
  computeMouthOpenAlpha,
  computePoutBlend,
  computeRoundedMouthScaleX,
  computeRoundedMouthScaleY,
  computeRoundedVowelAmount,
  computeRoundedVowelLocalScales,
  computeSafeMouthCornerLiftPx,
  evalDefaultFaceExtraJawDeltaY,
  evalJawMeshDeltaY,
  jawMeshSamples,
  mouthPoutCoverage,
  noseWrinkleLiftY,
  resolveJawMeshBottomY,
  wrinkleNoseInto,
} from './fineMouth.ts';
import {
  hasGridFold,
  hasGridFoldInRegion,
  limitGridBlend,
  restoreGridWinding,
} from './meshWinding.ts';
import { resolveMouthProfile, type ResolvedMouthProfile } from './mouthProfile.ts';
import {
  computeTailSpineSet,
  computeUnifiedSkirtBounds,
  resolveArmAnchor,
  selectTailSpine,
} from './rigAnchors.ts';
import {
  computeAppendageFrames,
  EAR_DEAD_ZONE,
  evalCantileverFlexInto,
  evalTuftTorque,
  isTuftHairPart,
  MIN_APPENDAGE_SPAN,
  resolveSinglePartAppendageInto,
  resolveTuftFrame,
  resolveTuftFrameInto,
  selectAppendageGroup,
  sideBucketOf,
  TUFT_DEAD_ZONE,
  type AppendageFrameSet,
  type CantileverFlexResult,
  type MutableAppendageFrame,
  type TuftFrame,
} from './appendageFrame.ts';
import { rigLayout } from './rigLayout.ts';
import {
  TURN_RAD,
  type AlphaMap,
  type FaceProfile,
  SkullSurface,
  smoothstep01,
} from './skullSurface.ts';
import { createProgram } from './characterProgram.ts';
import { evalBezierPath1D, evalCubicWarpDeltaInto, softLimit } from './bezierWarp.ts';
import { physicsParamCenter, physicsParamRange, type PhysicsChainSpec } from './physicsChains.ts';
import { hairRootBand, type HairRootBand } from './hairRoots.ts';
import {
  applyGripOffsetInPlace,
  applyRigidGripOffsetInPlace,
  applyRigidSE2GripFromRestInPlace,
  applySimilarityGripFromRestInPlace,
  applyTwoPointRigidSE2GripFromRestInPlace,
  deformPendantRestInPlace,
  evalPendantSwingAngle,
  gripAxisBreaks,
  resolveEffectiveGripMode,
  resolveGripOrder,
  sampleGridInto,
  sampleGridRigidFrameInto,
  type GripGridMesh,
} from './gripBinding.ts';
import { buildStrands, type Strand } from './strandBend.ts';
import type { FairRows } from './outlineFair.ts';

import { Headwear } from './headwear.ts';
import { releaseTilt, paintedGrid } from './rearHair.ts';
import { LidProjection } from './lidProjection.ts';
import { LipSeam } from './lipSeam.ts';
import { FrontHair } from './frontHair.ts';
import { Bodice, upperChest } from './bodice.ts';
import { SkirtSurface } from './skirtDrape.ts';
import { paintedCells } from './paintedCells.ts';
import { TextureSampler, samplingForGroup } from './textureSampling.ts';
import { CordMaterial } from './cordBridge.ts';
import { HairMaterial } from './hairMaterial.ts';

import {
  closedEyeAlpha,
  eyeGaze,
  gazeTravel,
  starAlpha,
  starScale,
  starTravelX,
  starTravelY,
} from './eyeOverlays.ts';
import { FringeFrame, drivesFringeEffects, fringeShadowAlpha, isDrawn } from './bangsLayers.ts';
import { TongueFrame, mouthCavityDrawn } from './tongue.ts';
import {
  Role,
  followsGaze,
  isCavityTongueName,
  isMouthRole,
  resolveRole,
  type RigRole,
} from './rigRoles.ts';
import {
  createHead9AxisDeformerState,
  head9AxisDeformerPointCount,
  headTurnOn,
  mapHead9AxisPointInto,
  updateHead9AxisDeformerState,
} from './head9Axis.ts';
import type { Head9AxisDeformerState, Head9AxisGridSet } from './head9Axis.ts';
import { angleFade } from './angleFade.ts';
import {
  compileKeyforms,
  evalKeyformsInto,
  evalKeyformsRotationInto,
  legacyPosesToKeyforms,
  type CompiledKeyforms,
} from './keyforms.ts';
import { addVertexShapeInto, blendSegment, evalBlendScalar, type VertexShape } from './blends.ts';
import { gridOnlyReason } from './partMesh.ts';
import { applyGlues, gluePairs, glueStrengthAt, type RigGlue } from './glue.ts';
import {
  DEFAULT_ARM_SWING,
  buildAutoBackSleeveDrapeWeights,
  easeOutward,
  outwardSwingLimit,
  sampleDrape,
  bindDrape,
  drapeDrive,
  sleeveBreath,
  sleeveFlutter,
  type ArmSwingConfig,
} from './armFrame.ts';
import { BodyShift } from './bodyShift.ts';
import {
  SIMPLE_HEAD_TURN_RAD,
  clampSimpleHeadAngle,
  projectSimpleHeadPointPrecomputed,
  resolveSimpleHeadSpan,
  simpleHeadLayerDepth,
} from './simpleHeadProjection.ts';

/** Twintail `swing`: defaults, and the share of the strand's length over which its root stays stiff. */
const SWING_FOLLOW = 0.25;
const SWING_BEND = 0.35;
const SWING_STIFF_ROOT = 0.25;

interface LidCacheEntry {
  part: LoadedPart;
  top: Float32Array;
  bot: Float32Array;
  i0: number;
  i1: number;
}

interface GlueBatchEntry {
  a: { rest: Float32Array; live: Float32Array };
  b: { rest: Float32Array; live: Float32Array };
  pairs: readonly number[];
  weight: number;
  strength: number;
}

interface RendererRuntime {
  cachedParts: readonly LoadedPart[] | null;
  cachedPartMap: Map<string, LoadedPart> | null;
  pFaceBase: LoadedPart | null;
  pEyeLSclera: LoadedPart | null;
  pEyeRSclera: LoadedPart | null;
  pEyeLLashesUpper: LoadedPart | null;
  pEyeRLashesUpper: LoadedPart | null;
  hasDedicatedBlush: boolean;
  glueEntries: GlueBatchEntry[];
  gluePool: GlueBatchEntry[];
  castX: number;
  castY: number;
  backShadow: CharacterRenderConfig['backHairShadow'];
  neckShadow: CharacterRenderConfig['neckShadow'];
  contactDepth: number;
  backShadowOffset: (caster: LoadedPart, out: [number, number]) => boolean;
  neckShadowOffset: (caster: LoadedPart, out: [number, number]) => boolean;
  contactShadowOffset: (caster: LoadedPart, out: [number, number]) => boolean;
  faceUniformValid: boolean;
  faceAxisX: number;
  faceAxisY: number;
  faceAxisZ: number;
  faceOriginX: number;
  faceOriginY: number;
  faceRowsTop: number;
  faceRowsBot: number;
  faceRowsMode: number;
  faceEdgeUploadedProfile: FaceProfile | null;
}

const rendererRuntimes = new WeakMap<Live2DWebGLRenderer, RendererRuntime>();

function getRendererRuntime(renderer: Live2DWebGLRenderer): RendererRuntime {
  let rt = rendererRuntimes.get(renderer);
  if (!rt) {
    const state: RendererRuntime = {
      cachedParts: null,
      cachedPartMap: null,
      pFaceBase: null,
      pEyeLSclera: null,
      pEyeRSclera: null,
      pEyeLLashesUpper: null,
      pEyeRLashesUpper: null,
      hasDedicatedBlush: false,
      glueEntries: [],
      gluePool: [],
      castX: 0,
      castY: 0,
      backShadow: undefined,
      neckShadow: undefined,
      contactDepth: 0,
      backShadowOffset: (caster, out) => {
        const shadow = state.backShadow!;
        const depth = shadow.depth;
        if (!depth) {
          out[0] = shadow.offsetX;
          out[1] = shadow.offsetY;
          return true;
        }
        const d =
          caster.role === Role.FACE_BASE
            ? depth.face
            : caster.role === Role.HAIR_BANGS
              ? depth.bangs
              : depth.side;
        out[0] = state.castX * d;
        out[1] = state.castY * d;
        return true;
      },
      neckShadowOffset: (caster, out) => {
        const depth = state.neckShadow!.depth;
        const d =
          caster.role === Role.FACE_BASE
            ? depth.face
            : caster.role === Role.HAIR_SIDE
              ? depth.side
              : -1;
        if (d < 0) return false;
        out[0] = state.castX * d;
        out[1] = state.castY * d;
        return true;
      },
      contactShadowOffset: (_, out) => {
        out[0] = state.castX * state.contactDepth;
        out[1] = state.castY * state.contactDepth;
        return true;
      },
      faceUniformValid: false,
      faceAxisX: NaN,
      faceAxisY: NaN,
      faceAxisZ: NaN,
      faceOriginX: NaN,
      faceOriginY: NaN,
      faceRowsTop: NaN,
      faceRowsBot: NaN,
      faceRowsMode: -1,
      faceEdgeUploadedProfile: null,
    };
    rt = state;
    rendererRuntimes.set(renderer, rt);
  }
  return rt;
}

function clearPartRefs(
  rt: RendererRuntime,
  skull: SkullSurface,
  lidL: LidProjection,
  lidR: LidProjection
): void {
  rt.cachedParts = null;
  rt.cachedPartMap = null;
  rt.pFaceBase = null;
  rt.pEyeLSclera = null;
  rt.pEyeRSclera = null;
  rt.pEyeLLashesUpper = null;
  rt.pEyeRLashesUpper = null;
  rt.hasDedicatedBlush = false;
  rt.glueEntries.length = 0;
  rt.gluePool.length = 0;
  rt.backShadow = undefined;
  rt.neckShadow = undefined;
  skull.faceBasePart = null;
  lidL.scleraPart = null;
  lidR.scleraPart = null;
  lidL.edgesCache = null;
  lidR.edgesCache = null;
}

function syncPartRefs(
  rt: RendererRuntime,
  parts: readonly LoadedPart[],
  partMap: Map<string, LoadedPart>,
  skull: SkullSurface,
  lidL: LidProjection,
  lidR: LidProjection
): void {
  if (rt.cachedParts === parts && rt.cachedPartMap === partMap) return;
  rt.cachedParts = parts;
  rt.cachedPartMap = partMap;
  rt.pFaceBase = partMap.get('face_base') ?? null;
  rt.pEyeLSclera = partMap.get('eye_L_sclera') ?? null;
  rt.pEyeRSclera = partMap.get('eye_R_sclera') ?? null;
  rt.pEyeLLashesUpper = partMap.get('eye_L_lashes_upper') ?? null;
  rt.pEyeRLashesUpper = partMap.get('eye_R_lashes_upper') ?? null;
  rt.hasDedicatedBlush = partMap.has('blush_L') || partMap.has('blush_R');
  skull.faceBasePart = rt.pFaceBase;
  lidL.scleraPart = rt.pEyeLSclera;
  lidR.scleraPart = rt.pEyeRSclera;
  if (lidL.edgesCache && lidL.edgesCache.part !== rt.pEyeLSclera) lidL.edgesCache = null;
  if (lidR.edgesCache && lidR.edgesCache.part !== rt.pEyeRSclera) lidR.edgesCache = null;
}

function setSkullRoleDepth(skull: SkullSurface, role: RigRole): RigRole {
  skull.simpleDepth = simpleHeadLayerDepth(role);
  return role;
}

function restoreSkullRoleDepth(skull: SkullSurface, role: RigRole, depth: number): RigRole {
  skull.simpleDepth = depth;
  return role;
}
const PARAM_KEYS: readonly ParamId[] = PARAM_DEFINITIONS.map((d) => d.id);
/** A parameter's value this frame; one that is not a number counts as the parameter at rest. */
const PARAM_REST = PARAM_DEFINITIONS.map((d) => d.defaultValue);
const paramOrRest = (p: ParamValues, i: number): number => {
  const v = p[PARAM_KEYS[i]];
  return Number.isFinite(v) ? v : PARAM_REST[i];
};
/** Clamped to 0..1; anything that is not a number is 0. */
const unit01 = (v: number): number => (v > 0 ? (v < 1 ? v : 1) : 0);

// How the upper body of a shoulder rig follows the body angles, in eye spans, measured
// on the reference rig. A sideways lean swings it about half as far as the generic rig
// does and sinks it a little; leaning forward it sinks like a bow while leaning back
// barely lifts it, and the chest moves a little further than the head above it.
const BODY_ROLL_SWING = 0.54;
const BODY_ROLL_SINK = 0.0041; // per degree of sideways lean
const BODY_BOW_SINK = 0.43; // at full forward lean
const BODY_BACK_RISE = 0.1; // at full backward lean
const BODY_PITCH_NECK = 0.04; // head against chest, at full lean either way
const BODY_UPPER = 0.8; // part of the upper span, up from the hips, over which the lean builds

// How much narrower the far cat ear gets on a full turn; the near one keeps its width.
const CAT_EAR_FAR_NARROW = 0.2;

// How far a fringe strand group at the fringe's edge lags the middle on a full turn, in spans.
const STRAND_GROUP_LAG = 0;
/** Share of a front strand's length over which its curve sets in below the hat (hairRootPin.arc). */
const CROWN_EASE = 0.25;
/** Share of the level turn the crown and hat keep when the head also looks up, and the fringe's tips. */
const CROWN_UP_TURN = 0.75;

/** Where that curve has come down to level, in fringe heights below the fringe's top. */
const ARC_END = 1.1;

/** y at x on a line given by points in order of x, level past its ends. */
function polylineY(line: readonly (readonly [number, number])[], x: number): number {
  if (x <= line[0][0]) return line[0][1];
  for (let i = 1; i < line.length; i++) {
    const [x1, y1] = line[i];
    if (x > x1) continue;
    const [x0, y0] = line[i - 1];
    return y0 + ((y1 - y0) * (x - x0)) / Math.max(1e-6, x1 - x0);
  }
  return line[line.length - 1][1];
}

/**
 * Canvas x whose turn a strandGroup piece takes: its own middle, or the x the rig names. Pieces
 * naming the same x move as one, so the cut between them never opens.
 */
function strandGroupX(group: boolean | number | undefined, b: PartRect): number {
  if (typeof group === 'number') return group;
  return group ? b.x + b.w / 2 : NaN;
}

/** Looking down and aside: share of a fringe tip's overlap with the far eye that it lifts by. */
const FAR_EYE_LIFT = 1.1;
// Length over which the back hair passes from the head's turn to its hanging motion, from the jaw down, in spans.
const BACK_HAND_OVER = 2.4;
// Extra room a full turn opens between the eye's outer corner and the hair beside it, in spans.
const EYE_CLEAR_TURN = 0.03;

// How far above its root, in spans, a cat ear meets the crown it moves with.
const CAT_EAR_SEAT = 0.5;

/** The role whose head-surface motion a part with headAnchor of each kind takes. */
const HEAD_ANCHOR_ROLE = {
  bangs: Role.HAIR_BANGS,
  side: Role.HAIR_SIDE,
  back: Role.BACK_HAIR_WARP,
  headwear: Role.MAID_HEADDRESS,
} as const satisfies Record<string, RigRole>;

function readAlpha(img: HTMLImageElement): AlphaMap | null {
  try {
    const w = img.naturalWidth,
      h = img.naturalHeight;
    if (!w || !h || typeof document === 'undefined') return null;
    const cv = document.createElement('canvas');
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, w, h).data;
    const a = new Uint8Array(w * h);
    for (let i = 0; i < a.length; i++) a[i] = d[i * 4 + 3];
    return { w, h, data: a };
  } catch {
    return null;
  }
}

/**
 * For every vertex, the signed distance (canvas px, + inside) to an alpha map's half-alpha
 * contour and the contour's inward normal at the nearest point, as [d, nx, ny] triples.
 */
function outlineDistances(alpha: AlphaMap, bounds: PartRect, verts: Float32Array): Float32Array {
  const { w, h, data } = alpha;
  const sx = bounds.w / w,
    sy = bounds.h / h;
  const at = (i: number, j: number) =>
    data[Math.max(0, Math.min(h - 1, j)) * w + Math.max(0, Math.min(w - 1, i))];
  const pts: number[] = [];
  const push = (fi: number, fj: number, i: number, j: number) => {
    // Inward normal: up the alpha gradient, in canvas units.
    let gx = (at(i + 1, j) - at(i - 1, j)) / sx;
    let gy = (at(i, j + 1) - at(i, j - 1)) / sy;
    const g = Math.hypot(gx, gy);
    if (g < 1e-6) return;
    gx /= g;
    gy /= g;
    pts.push(bounds.x + (fi + 0.5) * sx, bounds.y + (fj + 0.5) * sy, gx, gy);
  };
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const a = data[j * w + i] - 127.5;
      if (i + 1 < w) {
        const b = data[j * w + i + 1] - 127.5;
        if (a < 0 !== b < 0) push(i + a / (a - b), j, a > b ? i : i + 1, j);
      }
      if (j + 1 < h) {
        const b = data[(j + 1) * w + i] - 127.5;
        if (a < 0 !== b < 0) push(i, j + a / (a - b), i, a > b ? j : j + 1);
      }
    }
  }
  const out = new Float32Array((verts.length / 2) * 3);
  for (let v = 0, o = 0; v < verts.length; v += 2, o += 3) {
    const x = verts[v],
      y = verts[v + 1];
    let best = Infinity,
      k = -1;
    for (let q = 0; q < pts.length; q += 4) {
      const dd = (x - pts[q]) ** 2 + (y - pts[q + 1]) ** 2;
      if (dd < best) {
        best = dd;
        k = q;
      }
    }
    if (k < 0) {
      out[o] = 1e9;
      continue;
    }
    out[o] = (x - pts[k]) * pts[k + 2] + (y - pts[k + 1]) * pts[k + 3];
    out[o + 1] = pts[k + 2];
    out[o + 2] = pts[k + 3];
  }
  return out;
}

interface MouthLine {
  /** Rest distance to the outline (+ inside, canvas px) and its inward normal, [d, nx, ny]. */
  readonly distances: Float32Array;
  /** Scratch for the mouth-shaped mesh before correcting line width. */
  readonly plain: Float32Array;
}

/** Prepare the mouth layers whose outline keeps its width (render.mouthLine). */
function measureMouthLines(
  parts: readonly LoadedPart[],
  partMap: ReadonlyMap<string, LoadedPart>
): void {
  // The open mouth's layers share the cavity's outline; the rounded mouth has its own.
  const cavity = partMap.get('mouth_cavity');
  for (const part of parts) {
    const ref =
      part.role === Role.MOUTH_POUT ? part : part.role === Role.MOUTH_CAVITY ? cavity : undefined;
    part.mouthLine = ref?.alpha
      ? {
          distances: outlineDistances(ref.alpha, ref.meta.bounds, part.basePositions),
          plain: new Float32Array(part.basePositions.length),
        }
      : null;
  }
}

/** Depth of the curve of a shut lid, as a share of the eye's width. */
const LID_SHUT_BOW = 0.1;

const DEFAULT_RENDER_CONFIG: CharacterRenderConfig = {
  bangsShadow: { alpha: 0.2, offsetY: 11 },
};

type PropHandSlot = 'L' | 'R' | 'C';

interface PropHandSlotRoot {
  rootX: number;
  rootY: number;
}

interface PropHandSlotSet {
  L: PropHandSlotRoot | null;
  R: PropHandSlotRoot | null;
  C: PropHandSlotRoot | null;
}

function classifyPropHandSlot(
  sideSign: number,
  rootX: number,
  headBase0X: number,
  canvasWidth: number
): PropHandSlot {
  if (sideSign > 0) return 'L';
  if (sideSign < 0) return 'R';
  if (Math.abs(rootX - headBase0X) <= 0.15 * canvasWidth) return 'C';
  return rootX < headBase0X ? 'R' : 'L';
}

function computePropHandSlotSet(
  parts: readonly LoadedPart[],
  headBase0X: number,
  canvasWidth: number
): PropHandSlotSet {
  const slots: PropHandSlotSet = { L: null, R: null, C: null };
  // Prefer visible ungripped PROP_HAND, then any visible PROP_HAND, then any PROP_HAND.
  for (let pass = 0; pass < 3; pass++) {
    for (const p of parts) {
      if (p.role !== Role.PROP_HAND) continue;
      if (pass === 0 && (!p.meta.visible || p.meta.grip !== undefined)) continue;
      if (pass === 1 && !p.meta.visible) continue;
      const slot = classifyPropHandSlot(p.sideSign, p.rootX, headBase0X, canvasWidth);
      if (!slots[slot]) {
        slots[slot] = { rootX: p.rootX, rootY: p.rootY };
      }
    }
  }
  return slots;
}

interface UnifiedRigAnchors {
  headBase0X: number;
  headBase0Y: number;
  neckBase0X: number;
  neckBase0Y: number;
  tailSpines: ReturnType<typeof computeTailSpineSet>;
  propHandSlots: PropHandSlotSet;
  hasSkirtBounds: boolean;
  skirtX: number;
  skirtY: number;
  skirtW: number;
  skirtH: number;
  hairRoots: HairRootBand | null;
  hasBackHairBounds: boolean;
  backHairTopY: number;
  backHairH: number;
  hasBangsBounds: boolean;
  bangsTopY: number;
  bangsH: number;
  /** Centre and half width of the main fringe at rest, canvas px. */
  bangsCx: number;
  bangsHalfW: number;
  hasSideHairL: boolean;
  sideHairLRootX: number;
  sideHairLRootY: number;
  sideHairLTopY: number;
  sideHairLH: number;
  hasSideHairR: boolean;
  sideHairRRootX: number;
  sideHairRRootY: number;
  sideHairRTopY: number;
  sideHairRH: number;
  hasArmL: boolean;
  armLRootX: number;
  armLRootY: number;
  armLTopY: number;
  armLH: number;
  hasArmR: boolean;
  armRRootX: number;
  armRRootY: number;
  armRTopY: number;
  armRH: number;
  hasHeadFinL: boolean;
  headFinLRootX: number;
  headFinLRootY: number;
  hasHeadFinR: boolean;
  headFinRRootX: number;
  headFinRRootY: number;
  appendages: AppendageFrameSet;
  hasHeaddressBase: boolean;
  headdressRootX: number;
  headdressRootY: number;
  eyeGazeScaleX: number;
  eyeGazeScaleY: number;
  eyeBlinkScale: number;
}

const BustMode = {
  NONE: 0,
  /** Soft cloth/skin: every vertex samples the shared bust field (zero-seam across layers). */
  SOFT: 1,
  /** Rigid trinket resting on the chest: translates as one piece by the field at its anchor. */
  RIGID: 2,
} as const;
type BustMode = (typeof BustMode)[keyof typeof BustMode];

interface LoadedHead9AxisDeformer {
  id: string;
  /** Lattice divisions, or 0 for a 4x4 cubic Bezier grid. */
  cols: number;
  rows: number;
  zeros: Float32Array;
  bounds: PartRect;
  invW: number;
  invH: number;
  gridSet: Head9AxisGridSet;
  /** Parameter-driven keyform grid, compiled once at load. */
  keyforms: CompiledKeyforms;
  /** Blend layers on this deformer (rig.json blends), added after the main keyforms. */
  blends: CompiledKeyforms[];
  blendDx: Float32Array;
  blendDy: Float32Array;
  blendRot: Float32Array;
  liveDx: Float32Array;
  liveDy: Float32Array;
  active: boolean;
  /** Nested per-frame shape; parents always precede children. */
  state: Head9AxisDeformerState;
  rotation: boolean;
  /** Live [angle, scale] of a rotation deformer. */
  rot: Float32Array;
  /** 4x4 Bezier warps: deltas sampled at the 4x4 grid points, nested as a 3x3 lattice. */
  sampleDx: Float32Array | null;
  sampleDy: Float32Array | null;
}

interface LoadedPart {
  meta: Live2DPartMeta;
  /** Opacity blend layers (rig.json blends): param, keys, opacity difference per key. */
  blendOpacity: { param: string; keys: readonly number[]; values: readonly number[] }[] | null;
  /** Blend shapes on this part's vertices as authored (brushes / raw offsets), per blend. */
  vertexBlendSpecs:
    | { param: string; keys: readonly number[]; shapes: readonly VertexShape[] }[]
    | null;
  /** The same, sampled on the rest positions: one interleaved x/y offset array per key. */
  vertexBlends: { param: string; keys: readonly number[]; forms: Float32Array[] }[] | null;
  /** Per-frame sum of the vertex blends (scratch). */
  vertexOffset: Float32Array | null;
  /** A tongue drawn among the mouth cavity's layers (rigs without roles: "mouth_cavity_tongue"). */
  cavityTongue: boolean;
  /** Deformer tree chain (leaf first, then ancestors) as indices into the deformer list. */
  head9AxisDeformerChain: number[];
  role: RigRole;
  bustMode: BustMode;
  bustAnchorX: number;
  bustAnchorY: number;
  sideSign: number; // +1 = L, -1 = R, 0 = neutral
  isBowHead: boolean;
  isNeckSubPart: boolean;
  isIrisGlow: boolean;
  isTailGlow: boolean;
  isSkirtPanel: boolean;
  isSkirtRibbon: boolean;
  isBackLayer: boolean;
  hashPhase: number; // [-1, 1] deterministic phase offset for multi-strand hair/panels
  rootX: number; // Resolved canvas-pixel pivot X
  rootY: number; // Resolved canvas-pixel pivot Y
  texture: WebGLTexture;
  sampling: CharacterRenderConfig['sampling'];
  vertexBuffer: WebGLBuffer;
  uvBuffer: WebGLBuffer;
  indexBuffer: WebGLBuffer;
  wireIndexBuffer: WebGLBuffer;
  vao: WebGLVertexArrayObject;
  wireVao: WebGLVertexArrayObject;
  indexCount: number;
  paintedCount: number;
  /** Triangle vertex indices as drawn (grid cells or the custom mesh). */
  triangles: Uint16Array;
  wireIndexCount: number;
  basePositions: Float32Array;
  deformedPositions: Float32Array;
  jawReference: Float32Array | null;
  uvs: Float32Array;
  /** Grid layout for point sampling (grip bindings). */
  grid: GripGridMesh;
  /** Alpha of the face base, used to trace its outline for head turns. */
  alpha: AlphaMap | null;
  drapeWeights: Float32Array | null;
  mouthLine: MouthLine | null;
  /** render.backHairGlobe: per vertex, how much of the head turn the back hair takes (0 on its outline). */
  globeW: Float32Array | null;
  /** parts[].strand: the strand and where along it each vertex sits. */
  strand: Strand | null;
  strandAt: Float32Array | null;
  /** Precomputed cantilever tuft frame for tuft-mode HAIR_BANGS / HAIR_SIDE parts (null otherwise). */
  tuftFrame: TuftFrame | null;
  // Live per-frame shader outputs stored in-place (zero object/Map allocation)
  liveOpacity: number;
  liveLedGlow: number;
  liveCheekBlush: number;
  liveSparkleBoost: number;
  needsDeform: boolean;
  /** Part of a glue: deformed together with its partner so the seam is computed from fresh positions. */
  glued: boolean;
  bufferDirty: boolean;
  lastMetaOpacity: number;
}

interface LiveGlue {
  spec: RigGlue;
  a: LoadedPart;
  b: LoadedPart;
  /** [iA, iB, ...] vertex pairs found at rest. */
  pairs: number[];
}

function buildGlue(spec: RigGlue, partMap: ReadonlyMap<string, LoadedPart>): LiveGlue | null {
  const a = partMap.get(spec.a),
    b = partMap.get(spec.b);
  if (!a || !b) return null;
  const pairs = gluePairs(a.basePositions, b.basePositions, spec.near, spec.within);
  if (!pairs.length)
    console.warn(
      `Glue "${spec.id}": no vertices of "${spec.a}" and "${spec.b}" lie within ${spec.near} px of each other; it does nothing.`
    );
  a.glued = b.glued = true;
  return { spec, a, b, pairs };
}

interface CachedRigEntry {
  glues: LiveGlue[];
  armSwing: ArmSwingConfig;
  /** Outward swing limit per arm (radians; Infinity = no limit): [left, right]. */
  armOutLimit: [number, number];
  key: string;
  manifest: RigManifest;
  renderConfig: CharacterRenderConfig;
  parts: LoadedPart[];
  partMap: Map<string, LoadedPart>;
  layers: LayerSets;
  lashThroughParts: LoadedPart[];
  browParts: LoadedPart[];
  gripParts: LoadedPart[];
  head9AxisDeformers: LoadedHead9AxisDeformer[];
  hasIndependentPupilsL: boolean;
  hasIndependentPupilsR: boolean;
  anchors: UnifiedRigAnchors;
}

/** The part lists the draw loop walks besides the full one, built once per character. */
interface LayerSets {
  /** The fringe (bangs), in draw order. */
  fringe: LoadedPart[];
  /** The open mouth: cavity and lips, without the tongue. */
  cavity: LoadedPart[];
  pout: LoadedPart[];
  /** The tongue inside the mouth. */
  tongue: LoadedPart[];
  /** The tongue-out layer, in a rig that has one. */
  tongueOut: LoadedPart[];
  /** What casts render.backHairShadow on the back hair: the face, side locks and bangs. */
  backHairCasters: LoadedPart[];
  /** Rigid headwear casts onto the crown after the fringe, before the band. */
  brim: LoadedPart[];
  crown: LoadedPart[];
  /** What the head's shadow falls on: the back hair's strands and the globe's base; and its last layer. */
  backHairUnder: LoadedPart[];
  backHairLast: LoadedPart | null;
  backHairDome: LoadedPart | null;
  /** Strands that bend along their own line, parents first. */
  strands: Strand[];
}
/** Soft back-hair shadow: (dx, dy) in units of `soft` and each tap's share of the alpha (sum 1). */
const BACK_SHADOW_TAPS = [
  0, 0, 0.2, -0.5, 0, 0.12, 0.5, 0, 0.12, 0, -0.5, 0.12, 0, 0.5, 0.12, -1, -1, 0.08, 1, -1, 0.08,
  -1, 1, 0.08, 1, 1, 0.08,
];
const BACK_SHADOW_CENTER = [0, 0, 1];
/** The fringe's shadow on the skin: a soft cool violet. */
const FRINGE_SHADOW_COLOR = [0.24, 0.19, 0.42] as const;
const WIREFRAME_LIGHT_BG_COLOR = [0.114, 0.306, 0.847] as const;
const WIREFRAME_DARK_BG_COLOR = [0.322, 0.78, 1.0] as const;

export function resolveWireframeColor(
  options: Pick<RenderOptions, 'backgroundStyle' | 'wireframeColor'>
): readonly [number, number, number] {
  if (
    options.wireframeColor &&
    options.wireframeColor.length === 3 &&
    options.wireframeColor.every((c) => Number.isFinite(c))
  ) {
    return options.wireframeColor;
  }
  return options.backgroundStyle === 'studio' || options.backgroundStyle === 'md3'
    ? WIREFRAME_LIGHT_BG_COLOR
    : WIREFRAME_DARK_BG_COLOR;
}

const BACK_HAIR_SHADOW_COLOR = [0.3, 0.3, 0.36] as const;
const NO_LAYERS: LayerSets = {
  fringe: [],
  cavity: [],
  pout: [],
  tongue: [],
  tongueOut: [],
  backHairCasters: [],
  brim: [],
  crown: [],
  backHairUnder: [],
  backHairLast: null,
  backHairDome: null,
  strands: [],
};

/** Opacity as the rig and the layer switches give it; a hidden part counts as 0. */
const ownAlpha = (part: LoadedPart): number => (part.meta.visible ? part.meta.opacity : 0);
/** Opacity as drawn this frame, after the parameters had their say; a hidden part counts as 0. */
const liveAlpha = (part: LoadedPart): number => (part.meta.visible ? part.liveOpacity : 0);
/** The fringe layer that, while shown, casts the forehead shadow by itself. */
// A fringe split into strand groups (hair_bangs_L, ...) is still the main fringe, piece by piece.
const isMainFringe = (part: LoadedPart): boolean =>
  part.meta.id === 'hair_bangs' || part.meta.id.startsWith('hair_bangs_');

/** What drawPartMesh draws: 0 the part, 1 its wireframe, 2 a stencil of it, 3 its shadow, 4 a clip mask, 5 a stand-in tongue,
 * 6 the fringe coverage, 7 the joined fringe shadow, 8 the cavity, 9 its lip,
 * 10 a cast silhouette, 11 a group shadow, 12 a single receiver. */
type DrawMode = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;

const MAX_RIG_CACHE = 2;
const CLIP_MASK_MIN_OPACITY = 0.01;

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (typeof img.decode === 'function') {
        img.decode().then(
          () => resolve(img),
          () => resolve(img)
        );
      } else {
        resolve(img);
      }
    };
    img.onerror = (e) => reject(new Error(`Failed to load ${url}: ${String(e)}`));
    img.src = url;
  });
}

function hashIdToPhase(id: string): number {
  // Strip _upper / _lower suffix so paired hair strand segments share one seamless column phase
  const key = id.replace(/_(upper|lower)$/, '');
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 500 - 1; // [-1, 1)
}

/** Which torso layers ride the bust field, and how. Arms, skirts and legs never do. */
function classifyBustMode(
  role: RigRole,
  meta: Live2DPartMeta,
  bust: RigBustConfig | null
): BustMode {
  if (!bust || bust.amount <= 0) return BustMode.NONE;
  const b = meta.bounds;
  const x0 = Math.min(bust.left[0], bust.right[0]) - bust.radius[0];
  const x1 = Math.max(bust.left[0], bust.right[0]) + bust.radius[0];
  const y0 = Math.min(bust.left[1], bust.right[1]) - bust.radius[1];
  const y1 = Math.max(bust.left[1], bust.right[1]) + bust.radius[1];
  if (b.x > x1 || b.x + b.w < x0 || b.y > y1 || b.y + b.h < y0) return BustMode.NONE;
  switch (role) {
    case Role.BODY_INNER:
    case Role.BODY_GENERIC:
    case Role.JACKET_TORSO:
    case Role.STRAP:
      return BustMode.SOFT;
    case Role.CHEST_ACCESSORY: {
      const id = meta.id;
      return id.startsWith('bodice_') || id.startsWith('shoulder_lace_')
        ? BustMode.SOFT
        : BustMode.RIGID;
    }
    case Role.FALLBACK_BODY:
      return meta.group === 'body' ? BustMode.SOFT : BustMode.RIGID;
    default:
      return BustMode.NONE;
  }
}

/**
 * Normalized mesh breakpoints along one axis: the authored uniform grid, with every coarse cell
 * that overlaps [bandLo, bandHi] split down to ~fineStep. Keeps the original breakpoints, so
 * vertices outside the chest band are exactly where they were.
 */
function buildAxisBreaks(
  start: number,
  len: number,
  baseCount: number,
  bandLo: number,
  bandHi: number,
  fineStep: number
): number[] {
  const out: number[] = [0];
  const coarse = len / baseCount;
  for (let i = 0; i < baseCount; i++) {
    const a = start + i * coarse;
    const bEnd = a + coarse;
    const overlaps = fineStep > 0 && bEnd > bandLo && a < bandHi;
    const subdiv = overlaps ? Math.max(1, Math.ceil(coarse / fineStep)) : 1;
    for (let k = 1; k <= subdiv; k++) {
      out.push((i + k / subdiv) / baseCount);
    }
  }
  out[out.length - 1] = 1;
  return out;
}

/** Splits the cells of `breaks` (0-1 along an axis) that overlap [bandLo, bandHi] to `fineStep`. */
function refineAxisBreaks(
  breaks: number[],
  start: number,
  len: number,
  bandLo: number,
  bandHi: number,
  fineStep: number
): number[] {
  const out: number[] = [breaks[0]];
  for (let i = 1; i < breaks.length; i++) {
    const a = breaks[i - 1],
      b = breaks[i];
    const pa = start + a * len,
      pb = start + b * len;
    const subdiv = pb > bandLo && pa < bandHi ? Math.max(1, Math.ceil((pb - pa) / fineStep)) : 1;
    for (let k = 1; k <= subdiv; k++) out.push(a + ((b - a) * k) / subdiv);
  }
  return out;
}

/** Keep the authored grid and avoid zero-width cells when samples round to the same GPU coordinate. */
function addAxisSamples(
  breaks: readonly number[] | null,
  count: number,
  start: number,
  length: number,
  samples: readonly number[]
): number[] {
  const points = breaks ? [...breaks] : Array.from({ length: count + 1 }, (_, i) => i / count);
  const used = new Set(points.map((t) => Math.fround(start + t * length)));
  for (const sample of samples) {
    if (sample > start && sample < start + length && !used.has(Math.fround(sample))) {
      points.push((sample - start) / length);
      used.add(Math.fround(sample));
    }
  }
  return points.sort((a, b) => a - b);
}

function computeUnifiedAnchors(
  manifest: RigManifest,
  parts: LoadedPart[],
  partMap: Map<string, LoadedPart>
): UnifiedRigAnchors {
  const W = manifest.canvasWidth;
  const H = manifest.canvasHeight;

  const headBase0X = manifest.headPivot[0];
  const headBase0Y = manifest.headPivot[1];
  const neckBase0X = manifest.neckPivot[0];
  const neckBase0Y = manifest.neckPivot[1];

  const tailSpines = computeTailSpineSet(parts, partMap, W, H);
  const propHandSlots = computePropHandSlotSet(parts, headBase0X, W);
  const skirt = computeUnifiedSkirtBounds(parts, partMap);
  const backHairCore = partMap.get('hair_back_core') ?? partMap.get('back_hair');
  const sideHairL = partMap.get('hair_side_L');
  const sideHairR = partMap.get('hair_side_R');
  // A layer split into pieces (hair_bangs_L, hair_side_L_lower, ...) keeps the whole layer's
  // extent, so heights and widths measured along it do not change with the split.
  const extentOf = (id: string): { x: number; y: number; w: number; h: number } | null => {
    let x0 = Infinity,
      y0 = Infinity,
      x1 = -Infinity,
      y1 = -Infinity;
    for (const [pid, p] of partMap) {
      if (pid !== id && !pid.startsWith(id + '_')) continue;
      const b = p.meta.bounds;
      x0 = Math.min(x0, b.x);
      y0 = Math.min(y0, b.y);
      x1 = Math.max(x1, b.x + b.w);
      y1 = Math.max(y1, b.y + b.h);
    }
    return x0 < x1 ? { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } : null;
  };
  const bangsExt = extentOf('hair_bangs');
  const sideLExt = extentOf('hair_side_L');
  const sideRExt = extentOf('hair_side_R');
  const armL = resolveArmAnchor(parts, partMap, 'L');
  const armR = resolveArmAnchor(parts, partMap, 'R');
  const appendages = computeAppendageFrames(parts);
  const finL = appendages.headFin.L;
  const finR = appendages.headFin.R;
  const headdressBase = partMap.get('maid_headdress_base') ?? partMap.get('maid_headdress');
  const scleraL = partMap.get('eye_L_sclera');
  const scleraR = partMap.get('eye_R_sclera');
  let eyeGazeScaleX = 1.0;
  let eyeGazeScaleY = 1.0;
  let eyeBlinkScale = 1.0;
  if (scleraL || scleraR) {
    const avgW =
      scleraL && scleraR
        ? (scleraL.meta.bounds.w + scleraR.meta.bounds.w) * 0.5
        : (scleraL ?? scleraR)!.meta.bounds.w;
    const avgH =
      scleraL && scleraR
        ? (scleraL.meta.bounds.h + scleraR.meta.bounds.h) * 0.5
        : (scleraL ?? scleraR)!.meta.bounds.h;
    eyeGazeScaleX = Math.max(0.48, Math.min(1.0, avgW / 64));
    eyeGazeScaleY = Math.max(0.45, Math.min(1.0, avgH / 48));
    eyeBlinkScale = Math.max(0.55, Math.min(1.0, avgH / 48));
  }

  return {
    headBase0X,
    headBase0Y,
    neckBase0X,
    neckBase0Y,
    tailSpines,
    propHandSlots,
    ...skirt,
    hairRoots: hairRootBand(
      bangsExt ?? undefined,
      backHairCore?.meta.bounds,
      (manifest.eyeLCenter[1] + manifest.eyeRCenter[1]) * 0.5
    ),
    hasBackHairBounds: Boolean(backHairCore),
    backHairTopY: backHairCore ? backHairCore.meta.bounds.y : 0,
    backHairH: backHairCore ? Math.max(1, backHairCore.meta.bounds.h) : 1,
    hasBangsBounds: Boolean(bangsExt),
    bangsTopY: bangsExt ? bangsExt.y : 0,
    bangsH: bangsExt ? Math.max(1, bangsExt.h) : 1,
    bangsCx: bangsExt ? bangsExt.x + bangsExt.w / 2 : 0,
    bangsHalfW: bangsExt ? Math.max(1, bangsExt.w / 2) : 1,
    hasSideHairL: Boolean(sideHairL),
    sideHairLRootX: sideHairL ? sideHairL.rootX : 0,
    sideHairLRootY: sideHairL ? sideHairL.rootY : 0,
    sideHairLTopY: sideLExt ? sideLExt.y : 0,
    sideHairLH: sideLExt ? Math.max(1, sideLExt.h) : 1,
    hasSideHairR: Boolean(sideHairR),
    sideHairRRootX: sideHairR ? sideHairR.rootX : 0,
    sideHairRRootY: sideHairR ? sideHairR.rootY : 0,
    sideHairRTopY: sideRExt ? sideRExt.y : 0,
    sideHairRH: sideRExt ? Math.max(1, sideRExt.h) : 1,
    hasArmL: Boolean(armL),
    armLRootX: armL ? armL.rootX : 0,
    armLRootY: armL ? armL.rootY : 0,
    armLTopY: armL ? armL.meta.bounds.y : 0,
    armLH: armL ? Math.max(1, armL.meta.bounds.h) : 1,
    hasArmR: Boolean(armR),
    armRRootX: armR ? armR.rootX : 0,
    armRRootY: armR ? armR.rootY : 0,
    armRTopY: armR ? armR.meta.bounds.y : 0,
    armRH: armR ? Math.max(1, armR.meta.bounds.h) : 1,
    hasHeadFinL: Boolean(finL),
    headFinLRootX: finL ? finL.rootX : 0,
    headFinLRootY: finL ? finL.rootY : 0,
    hasHeadFinR: Boolean(finR),
    headFinRRootX: finR ? finR.rootX : 0,
    headFinRRootY: finR ? finR.rootY : 0,
    appendages,
    hasHeaddressBase: Boolean(headdressBase),
    headdressRootX: headdressBase ? headdressBase.rootX : 0,
    headdressRootY: headdressBase ? headdressBase.rootY : 0,
    eyeGazeScaleX,
    eyeGazeScaleY,
    eyeBlinkScale,
  };
}

/** How far a full closed-mouth pucker presses the mouth corners down, in rig pixels. */
const CLOSED_PUCKER_CORNER_DROP_PX = 5.5;

/** Samples a part's vertex blend shapes on its current rest positions (at load, after a move). */
function sampleVertexBlends(part: LoadedPart): void {
  if (!part.vertexBlendSpecs) return;
  const n = part.basePositions.length;
  part.vertexBlends = part.vertexBlendSpecs.map((spec) => ({
    param: spec.param,
    keys: spec.keys,
    forms: spec.shapes.map((sh) => {
      const f = new Float32Array(n);
      addVertexShapeInto(sh, part.basePositions, f);
      return f;
    }),
  }));
  part.vertexOffset = new Float32Array(n);
}

function hasSkirtSway2Output(chains: readonly PhysicsChainSpec[] | null | undefined): boolean {
  if (!chains) return true;
  for (let i = 0; i < chains.length; i++) {
    const outputs = chains[i].outputs;
    for (let j = 0; j < outputs.length; j++) {
      if (outputs[j].param === 'ParamSkirtSway2') return true;
    }
  }
  return false;
}

function dynamicPendantDriver(manifest: RigManifest, p: ParamValues): number {
  const explicit = p.ParamHeadPendant ?? 0;
  if (explicit !== 0) return explicit;
  const chains = manifest.physics;
  if (!chains) return 0;
  let hairSideChain: PhysicsChainSpec | null = null;
  let hairSideNode = 0;
  let hairSideClamp: number | undefined;
  for (let i = 0; i < chains.length; i++) {
    const c = chains[i];
    for (let j = 0; j < c.outputs.length; j++) {
      const o = c.outputs[j];
      if (o.param === 'ParamHeadPendant') return 0;
      if (o.param === 'ParamHairSide1' && !hairSideChain) {
        hairSideChain = c;
        hairSideNode = o.node;
        hairSideClamp = o.clamp;
      }
    }
  }
  const side = p.ParamHairSide1 ?? 0;
  if (side === 0 || !hairSideChain) return 0;
  const params = p as unknown as Record<string, number>;
  let target = 0;
  for (let i = 0; i < hairSideChain.angle.length; i++) {
    const t = hairSideChain.angle[i];
    if (!t.param) continue;
    const v = params[t.param];
    const center = t.center ?? physicsParamCenter(t.param);
    target += ((Number.isFinite(v) ? v - center : 0) / physicsParamRange(t.param)) * t.weight;
  }
  const node = hairSideChain.nodes[hairSideNode];
  const raw = softLimit(target * (node ? node.scale : 1)) * (hairSideChain.mix ?? 1);
  const staticEq =
    hairSideClamp !== undefined ? Math.max(-hairSideClamp, Math.min(hairSideClamp, raw)) : raw;
  return side - staticEq;
}

export interface LoadRigOptions {
  resolveAssetUrl?: (src: string, part: Live2DPartMeta) => string;
  loadImage?: (url: string) => Promise<HTMLImageElement>;
}

export interface Live2DWebGLDisposeOptions {
  /** Release the WebGL2 context via WEBGL_lose_context; only pass for disposable offscreen canvases. */
  releaseContext?: boolean;
}

export interface Live2DWebGLRendererOptions extends LoadRigOptions {
  onContextRestored?: () => void;
  /** Only for a disposable canvas whose caller cannot reuse it after construction fails. */
  releaseContextOnInitFailure?: boolean;
}

export class Live2DWebGLRenderer {
  private readonly defaultAssets: LoadRigOptions;
  private readonly loaderIds = new WeakMap<NonNullable<LoadRigOptions['loadImage']>, number>();
  private nextLoaderId = 1;
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private manifest: RigManifest | null = null;
  private renderConfig: CharacterRenderConfig = DEFAULT_RENDER_CONFIG;
  private hasIndependentPupilsL = false;
  private hasIndependentPupilsR = false;
  private parts: LoadedPart[] = [];
  private partMap = new Map<string, LoadedPart>();
  private layers: LayerSets = NO_LAYERS;
  private deferredMouthParts: LoadedPart[] | null = null;
  private readonly fringeFrame = new FringeFrame();
  private readonly tongue = new TongueFrame();
  private readonly fine = new MouthDetail();
  private readonly lips = new LipSeam();
  private lashThroughParts: LoadedPart[] = [];
  private browParts: LoadedPart[] = [];
  private gripParts: LoadedPart[] = [];
  private head9AxisDeformers: LoadedHead9AxisDeformer[] = [];
  private head9AxisStates: Head9AxisDeformerState[] = [];
  private h9LocalSet = false;
  private h9LocalX = 0;
  private h9LocalY = 0;
  private h9MapOut = new Float32Array(2);
  private head9AxisDirty = false;
  private glues: LiveGlue[] = [];
  private armSwing: ArmSwingConfig = DEFAULT_ARM_SWING;
  private armOutLimit: [number, number] = [Infinity, Infinity];
  private anchors: UnifiedRigAnchors | null = null;
  private rigCache: CachedRigEntry[] = [];
  private disposed = false;
  private contextLost = false;
  private hasVisibleAnimatedProp = false;
  private onContextRestoredCallback: (() => void) | null = null;
  private loadVersion = 0;

  // Preallocated Zero-GC scratch buffers
  private faceWarpDx = new Float32Array(16);
  private faceWarpDy = new Float32Array(16);
  private backHairWarpDx = new Float32Array(16);
  private backHairWarpDy = new Float32Array(16);
  private skirtWarpDx = new Float32Array(16);
  private skirtWarpDy = new Float32Array(16);
  private skirtSwayRowDiff = new Float32Array(4);
  private hasSkirtSway2 = true;
  private fSkirtSway2 = 0;
  private warpOut = new Float32Array(2);
  /** Scratch point for helpers that hand back a position (float32, like the vertex buffers). */
  private readonly xy = new Float32Array(2);
  private readonly roundedVowelScratch = new Float64Array(3);
  private tmpX = 0;
  private tmpY = 0;
  private lastRotRad = NaN;
  private lastRotCos = 1;
  private lastRotSin = 0;
  private lastParams = new Float32Array(PARAM_KEYS.length);
  private lastParamsValid = false;
  private lastTurnOn = false;
  private hitPixel = new Uint8Array(4);

  // Hoisted frame-constant kinematics (computed ONCE per frame — zero closures!)
  // Shoulder model for rigs with a supported torso layout.
  private neckJoin?: readonly [number, number];
  private readonly skull = new SkullSurface();
  private skullRole = Role.FACE_BASE as RigRole;
  private poseSpan = 0;
  /** Length scale for long hair hanging back down on a head tilt; 0 leaves the hair rigid. */
  private hangSpan = 0;
  private shoulderLift = 0;
  private shoulderSlope = 0;
  /** Whether the rig's head deformers run this frame: the viewer's switch, on a rig that has them. */
  private fTurnOn = false;
  /**
   * The head's turn and nod as the built-in parallax sees them (-1 to 1): scaled down, or to
   * nothing, by a rig whose deformers do the turning.
   */
  private fTurnX = 0;
  private fTurnY = 0;
  private fAx = 0;
  private fAy = 0;
  private fAzRad = 0;
  private fBx = 0;
  private fBy = 0;
  private fBzRad = 0;
  private fBreath = 0;
  private fBodyPivotX = 0;
  private fBodyPivotY = 0;
  private fNeckBase0X = 0;
  private fNeckBase0Y = 0;
  private fNeckCollarY = 0;
  private fNeckSpan = 24;
  private fHeadBase0X = 0;
  private fHeadBase0Y = 0;
  private fUpperSpan = 1;
  private fLiveNeckBaseX = 0;
  private fLiveNeckBaseY = 0;
  private fLiveBodyRollAtNeck = 0;
  /** Share of the body's lean the neck takes back, keeping the head upright. */
  private fNeckUpright = 0;
  /** Height of the head over the chest that a forward or back lean adds, in px. */
  private fNeckPitchY = 0;
  private fNeckRoll = 0;
  private fNeckFollowX = 0;
  /** The collar's top edge comes from the pack: below it the body, not the neck, moves it. */
  private fCollarPinned = false;
  /** Where the chest's breathing swell starts (the rig's own collar line). */
  private fChestTopY = 0;
  private fLiveHeadPivotX = 0;
  private fLiveHeadPivotY = 0;
  private fCosHeadRoll = 1;
  private fSinHeadRoll = 0;
  /** The head's tilt relative to the body (radians): the part long hanging hair takes back. */
  private fHeadOwnRoll = 0;
  /** The body roll component carried through to the head (radians). */
  private fBodyRollAtHead = 0;
  private readonly flexScratch: CantileverFlexResult = { wMid: 0, wTip: 0 };
  private readonly appendageScratch: MutableAppendageFrame = {
    rootX: 0,
    rootY: 0,
    axisX: 0,
    axisY: 1,
    axialSpan: MIN_APPENDAGE_SPAN,
    dropSpan: MIN_APPENDAGE_SPAN,
  };
  private readonly tuftScratch: TuftFrame = {
    rootX: 0,
    rootY: 0,
    axisX: 0,
    axisY: -1,
    axialSpan: MIN_APPENDAGE_SPAN,
  };
  private fOpenL = 1;
  private fOpenR = 1;
  private fSmileL = 0;
  private fSmileR = 0;
  /** Where each eye looks, -1 to 1: left x, left y, right x, right y. */
  private readonly look = [0, 0, 0, 0];
  private fStarry = 0;
  private fMouthOpen = 0;
  private fMouthForm = 0;
  private fMouthFunnel = 0;
  private fMouthPucker = 0;
  private fMouthX = 0;
  /** Whether any mouth cavity layer shows this frame. */
  private fCavityShown = false;
  /** ParamNoseSneer, 0 to 1. */
  private fSneer = 0;
  private fCheekPuff = 0;
  private fClosedFactorL = 0;
  private fClosedFactorR = 0;
  /** The part of fClosedFactor that comes from a smile, not a blink (render.lashBend). */
  private fSmileClosedL = 0;
  private fSmileClosedR = 0;
  private fLashBend = false;
  private layout = rigLayout([], DEFAULT_RENDER_CONFIG);
  private readonly lidL = new LidProjection();
  private readonly lidR = new LidProjection();
  private fMouthLine = false;
  private fPoutAlpha = 0;
  private fPoutBlend = 0;
  private fMouthFallbackWeight = 0;
  private fSingleTopologyRoundness = 0;
  private fAngleXDeg = 0;
  private fAngleYDeg = 0;
  private fOpenAlpha = 0;
  private fClosedMouthAlpha = 1;
  private fMouthScaleX = 1;
  private fMouthScaleY = 1;
  private fMouthShiftX = 0;
  private mouthProfile: ResolvedMouthProfile = resolveMouthProfile(undefined);
  private fTeethHingeV = 0.22;
  private fJawMesh: RigJawMeshConfig | null = null;
  private fJawCenterX = 0;
  private fJawDropPx = 0;
  private fJawMeshDeltaPx = 0;
  private fTailTravelActive = false;
  private fPendantSwing = 0;
  private fTimeSec = 0;
  private fBustActive = false;
  private fBustDX = 0;
  private fBustDY = 0;
  private fBustSquash = 0;
  private fBustLX = 0;
  private fBustLY = 0;
  private fBustRX = 0;
  private fBustRY = 0;
  private fBustInvRx = 1;
  private fBustInvRy = 1;
  private fBustRx = 1;
  private fBustRy = 1;

  // Uniform locations
  private uCanvasSize: WebGLUniformLocation | null = null;
  private uViewportSize: WebGLUniformLocation | null = null;
  private uZoom: WebGLUniformLocation | null = null;
  private uPan: WebGLUniformLocation | null = null;
  private uOffsetPx: WebGLUniformLocation | null = null;
  private uTex: WebGLUniformLocation | null = null;
  private uOpacity: WebGLUniformLocation | null = null;
  private uAlphaCutoff: WebGLUniformLocation | null = null;
  private uLedGlow: WebGLUniformLocation | null = null;
  private uCheekBlush: WebGLUniformLocation | null = null;
  private uSparkleBoost: WebGLUniformLocation | null = null;
  private uHeadAngles: WebGLUniformLocation | null = null;
  private uFaceAxis: WebGLUniformLocation | null = null;
  private uFaceOrigin: WebGLUniformLocation | null = null;
  private uNose: WebGLUniformLocation | null = null;
  private uNoseAxis: WebGLUniformLocation | null = null;
  private uFaceEdge: WebGLUniformLocation | null = null;
  private uFaceRows: WebGLUniformLocation | null = null;
  private readonly faceEdgeData = new Float32Array(48);
  private faceEdgeProfile: FaceProfile | null = null;
  private noseRest: { manifest: RigManifest; x: number; y: number } | null = null;
  private facePass = false;
  private uMode: WebGLUniformLocation | null = null;
  private castTransform = new Float32Array(4);
  private uCastStep: WebGLUniformLocation | null = null;
  private uCastRamp: WebGLUniformLocation | null = null;
  private uCast: WebGLUniformLocation | null = null;
  private uShadowCol: WebGLUniformLocation | null = null;
  private readonly hairMaterial = new HairMaterial();
  private readonly bodice = new Bodice();
  private readonly skirtSurface = new SkirtSurface();
  private cullEmpty = false;
  private readonly sampling = new TextureSampler();
  private readonly cordMaterial = new CordMaterial();
  private readonly headwear = new Headwear();
  private readonly napePivot = new Float32Array(2);
  private napeActive = false;
  private uLidShade: WebGLUniformLocation | null = null;
  private lidShade = 0;
  private uLashFold: WebGLUniformLocation | null = null;
  private lashFoldActive = false;
  private uVClip: WebGLUniformLocation | null = null;
  private cachedVClipX = NaN;
  private cachedVClipY = NaN;
  private vClipScratch = new Float32Array(2);
  private uClipMask: WebGLUniformLocation | null = null;
  private uUseClip: WebGLUniformLocation | null = null;
  // Screen-sized coverage of the part that clips the next draw (see beginMask).
  private clipFbo: WebGLFramebuffer | null = null;
  private clipTex: WebGLTexture | null = null;
  private clipW = 0;
  private clipH = 0;

  // WebGL2 state cache
  private readonly bodyShift = new BodyShift();
  private cachedProgram: WebGLProgram | null = null;
  private cachedVao: WebGLVertexArrayObject | null = null;
  private cachedTexUnit = -1;
  private cachedBoundTexture: WebGLTexture | null = null;
  private cachedArrayBuffer: WebGLBuffer | null = null;
  private cachedBlendEnabled: boolean | null = null;
  private cachedBlendSrc = -1;
  private cachedBlendDst = -1;
  private cachedStencilTest: boolean | null = null;
  private cachedColorMask: boolean | null = null;
  private cachedTexUniformBound = false;
  private cachedMode = -1;
  private cachedOpacity = NaN;
  private cachedAlphaCutoff = NaN;
  private cachedLedGlow = NaN;
  private cachedCheekBlush = NaN;
  private cachedSparkleBoost = NaN;
  private cachedOffsetX = NaN;
  private cachedOffsetY = NaN;
  private cachedCanvasW = NaN;
  private cachedCanvasH = NaN;
  private cachedViewportW = NaN;
  private cachedViewportH = NaN;
  private cachedZoom = NaN;
  private cachedPanX = NaN;
  private cachedPanY = NaN;

  /** Forgets the loaded character: its parts, its lists and what the last frame left behind. */
  private dropCharacter(): void {
    this.parts = [];
    this.partMap.clear();
    this.layers = NO_LAYERS;
    this.deferredMouthParts = null;
    this.lashThroughParts = [];
    this.browParts = [];
    this.gripParts = [];
    this.head9AxisDeformers = [];
    this.head9AxisStates = [];
    this.lastTurnOn = false;
    this.tongue
      .set(0)
      .plan(NO_LAYERS.cavity, NO_LAYERS.tongue, NO_LAYERS.tongueOut, ownAlpha, liveAlpha);
    this.fCavityShown = false;
    this.fPoutAlpha = 0;
    this.fPoutBlend = 0;
    this.fMouthFallbackWeight = 0;
    this.fSingleTopologyRoundness = 0;
    this.fJawMesh = null;
    this.fJawCenterX = 0;
    this.fJawDropPx = 0;
    this.fJawMeshDeltaPx = 0;
    this.bodyShift.rest();
    this.lastParamsValid = false;
    this.anchors = null;
    clearPartRefs(getRendererRuntime(this), this.skull, this.lidL, this.lidR);
  }

  private readonly handleContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    this.loadVersion++;
    this.rigCache = [];
    this.dropCharacter();
    this.manifest = null;
    this.clipFbo = null;
    this.clipTex = null;
    this.clipW = 0;
    this.clipH = 0;
    this.resetGlStateCache();
  };

  private readonly handleContextRestored = (): void => {
    if (this.disposed || !this.contextLost || this.gl.isContextLost()) return;
    this.initProgramAndUniforms();
    this.contextLost = false;
    this.onContextRestoredCallback?.();
  };

  constructor(canvas: HTMLCanvasElement, options?: Live2DWebGLRendererOptions) {
    this.defaultAssets = options ?? {};
    this.canvas = canvas;
    this.onContextRestoredCallback = options?.onContextRestored ?? null;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      stencil: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) throw new Error('WebGL2 is not supported in this browser.');
    this.gl = gl;
    try {
      this.program = createProgram(gl);
      this.bindUniformLocations();
      this.resetGlStateCache();
    } catch (err) {
      if (options?.releaseContextOnInitFailure) this.releaseContext();
      throw err;
    }

    canvas.addEventListener('webglcontextlost', this.handleContextLost);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored);
  }

  private initProgramAndUniforms(): void {
    this.program = createProgram(this.gl);
    this.bindUniformLocations();
    this.resetGlStateCache();
  }

  private bindUniformLocations(): void {
    const gl = this.gl;
    this.uCanvasSize = gl.getUniformLocation(this.program, 'u_canvasSize');
    this.uViewportSize = gl.getUniformLocation(this.program, 'u_viewportSize');
    this.uZoom = gl.getUniformLocation(this.program, 'u_zoom');
    this.uPan = gl.getUniformLocation(this.program, 'u_pan');
    this.uOffsetPx = gl.getUniformLocation(this.program, 'u_offsetPx');
    this.uTex = gl.getUniformLocation(this.program, 'u_tex');
    this.uOpacity = gl.getUniformLocation(this.program, 'u_opacity');
    this.uAlphaCutoff = gl.getUniformLocation(this.program, 'u_alphaCutoff');
    this.uLedGlow = gl.getUniformLocation(this.program, 'u_ledGlow');
    this.uCheekBlush = gl.getUniformLocation(this.program, 'u_cheekBlush');
    this.uSparkleBoost = gl.getUniformLocation(this.program, 'u_sparkleBoost');
    this.uHeadAngles = gl.getUniformLocation(this.program, 'u_headAngles');
    this.uFaceOrigin = gl.getUniformLocation(this.program, 'u_faceOrigin');
    this.uNose = gl.getUniformLocation(this.program, 'u_nose');
    this.uNoseAxis = gl.getUniformLocation(this.program, 'u_noseAxis');
    this.uFaceEdge = gl.getUniformLocation(this.program, 'u_faceEdge');
    this.uFaceRows = gl.getUniformLocation(this.program, 'u_faceRows');
    this.uFaceAxis = gl.getUniformLocation(this.program, 'u_faceAxis');
    this.uMode = gl.getUniformLocation(this.program, 'u_mode');
    this.uCastStep = gl.getUniformLocation(this.program, 'u_castStep');
    this.uCastRamp = gl.getUniformLocation(this.program, 'u_castRamp');
    this.uCast = gl.getUniformLocation(this.program, 'u_cast');
    this.uShadowCol = gl.getUniformLocation(this.program, 'u_shadowCol');
    gl.useProgram(this.program);
    gl.uniform3f(
      this.uShadowCol,
      FRINGE_SHADOW_COLOR[0],
      FRINGE_SHADOW_COLOR[1],
      FRINGE_SHADOW_COLOR[2]
    );
    this.hairMaterial.bind(gl, this.program);
    this.cordMaterial.bind(gl, this.program);
    this.sampling.bind(gl, this.program);
    this.lips.bind(gl, this.program);
    this.uLidShade = gl.getUniformLocation(this.program, 'u_lidShade');
    this.lidShade = 0;
    this.uLashFold = gl.getUniformLocation(this.program, 'u_lashFold');
    this.lashFoldActive = false;
    this.uVClip = gl.getUniformLocation(this.program, 'u_vClip');
    this.uClipMask = gl.getUniformLocation(this.program, 'u_clipMask');
    this.uUseClip = gl.getUniformLocation(this.program, 'u_useClip');
  }

  private resetGlStateCache(): void {
    this.cachedProgram = null;
    this.cachedVao = null;
    this.cachedTexUnit = -1;
    this.cachedBoundTexture = null;
    this.cachedArrayBuffer = null;
    this.cachedBlendEnabled = null;
    this.cachedBlendSrc = -1;
    this.cachedBlendDst = -1;
    this.cachedStencilTest = null;
    this.cachedColorMask = null;
    this.cachedTexUniformBound = false;
    this.cachedMode = -1;
    this.cachedVClipX = NaN;
    this.cachedVClipY = NaN;
    this.cachedOpacity = NaN;
    this.cachedAlphaCutoff = NaN;
    this.cachedLedGlow = NaN;
    this.cachedCheekBlush = NaN;
    this.cachedSparkleBoost = NaN;
    this.cachedOffsetX = NaN;
    this.cachedOffsetY = NaN;
    this.cachedCanvasW = NaN;
    this.cachedCanvasH = NaN;
    this.cachedViewportW = NaN;
    this.cachedViewportH = NaN;
    this.cachedZoom = NaN;
    this.cachedPanX = NaN;
    this.cachedPanY = NaN;
    this.faceEdgeProfile = null;
    const rt = rendererRuntimes.get(this);
    if (rt) {
      rt.faceUniformValid = false;
      rt.faceAxisX = NaN;
      rt.faceAxisY = NaN;
      rt.faceAxisZ = NaN;
      rt.faceOriginX = NaN;
      rt.faceOriginY = NaN;
      rt.faceRowsTop = NaN;
      rt.faceRowsBot = NaN;
      rt.faceRowsMode = -1;
      rt.faceEdgeUploadedProfile = null;
    }
  }

  private getRigCacheKey(
    manifest: RigManifest,
    config: CharacterRenderConfig = DEFAULT_RENDER_CONFIG
  ): string {
    // Material and mesh options can be edited without a change in the rig JSON.
    return `${manifest.packId}::${manifest.contentHash}::${JSON.stringify(config)}`;
  }

  private releaseParts(parts: LoadedPart[]): void {
    const gl = this.gl;
    gl.bindVertexArray(null);
    for (const old of parts) {
      gl.deleteVertexArray(old.vao);
      gl.deleteVertexArray(old.wireVao);
      gl.deleteTexture(old.texture);
      gl.deleteBuffer(old.vertexBuffer);
      gl.deleteBuffer(old.uvBuffer);
      gl.deleteBuffer(old.indexBuffer);
      gl.deleteBuffer(old.wireIndexBuffer);
    }
  }

  private activateRigEntry(entry: CachedRigEntry, incomingManifest: RigManifest): void {
    const incomingMap = new Map<string, Live2DPartMeta>();
    for (const m of incomingManifest.parts) {
      incomingMap.set(m.id, m);
    }
    for (const p of entry.parts) {
      const m = incomingMap.get(p.meta.id);
      if (m) {
        p.meta.visible = m.visible;
        p.meta.opacity = m.opacity;
      }
      p.needsDeform = true;
      p.bufferDirty = true;
    }
    this.manifest = incomingManifest;
    this.hasSkirtSway2 = hasSkirtSway2Output(incomingManifest.physics);
    this.mouthProfile = resolveMouthProfile(incomingManifest.mouth);
    this.fTeethHingeV = incomingManifest.mouth?.hingeV ?? 0.22;
    this.renderConfig = entry.renderConfig;
    this.hasIndependentPupilsL = entry.hasIndependentPupilsL;
    this.hasIndependentPupilsR = entry.hasIndependentPupilsR;
    this.parts = entry.parts;
    this.partMap = entry.partMap;
    syncPartRefs(
      getRendererRuntime(this),
      entry.parts,
      entry.partMap,
      this.skull,
      this.lidL,
      this.lidR
    );
    this.glues = entry.glues;
    this.armSwing = entry.armSwing;
    this.armOutLimit = entry.armOutLimit;
    this.layers = entry.layers;
    // Only rigs with a clipped pout need current-frame mask opacity before
    // deforming the mouth. The authored draw order remains unchanged.
    this.deferredMouthParts = entry.layers.pout.some((part) => part.meta.clipBy)
      ? entry.parts.filter((part) => isMouthRole(part.role))
      : null;
    this.lashThroughParts = entry.lashThroughParts;
    this.browParts = entry.browParts;
    this.gripParts = entry.gripParts;
    this.head9AxisDeformers = entry.head9AxisDeformers;
    this.head9AxisStates = entry.head9AxisDeformers.map((d) => d.state);
    this.anchors = entry.anchors;
    this.layout = rigLayout(this.parts, this.renderConfig);
    this.refreshClothAnchors();
    this.refreshAppendageAnchors();
    this.refreshPropHandAnchors();
    this.hasVisibleAnimatedProp = entry.parts.some(
      (p) => p.meta.visible && p.role === Role.PROP_FLOAT
    );
    this.lastParamsValid = false;
    this.lastTurnOn = false;
    this.resetGlStateCache();
  }

  /** Editors call this after changing deformer keyforms in place, so the next frame redeforms. */
  public markHead9AxisDirty(): void {
    this.head9AxisDirty = true;
  }

  /** Live deformed vertex positions of a part (canvas px, x/y interleaved), or null. */
  public getPartDeformedPositions(partId: string): Float32Array | null {
    const part = this.partMap.get(partId);
    return part ? (part.deformedPositions as Float32Array) : null;
  }

  /** Rest vertex positions of a part (canvas px, x/y interleaved), or null. */
  public getPartBasePositions(partId: string): Float32Array | null {
    const part = this.partMap.get(partId);
    return part ? (part.basePositions as Float32Array) : null;
  }

  public async loadRig(
    manifest: RigManifest,
    renderConfig: CharacterRenderConfig = DEFAULT_RENDER_CONFIG,
    signal?: AbortSignal,
    loadOptions?: LoadRigOptions
  ): Promise<void> {
    if (this.contextLost || this.disposed || signal?.aborted) return;
    const gl = this.gl;
    const version = ++this.loadVersion;
    const resolve = loadOptions?.resolveAssetUrl ?? this.defaultAssets?.resolveAssetUrl;
    const loader = loadOptions?.loadImage ?? this.defaultAssets?.loadImage;
    let cacheKey = this.getRigCacheKey(manifest, renderConfig);
    // Asset redirects can change independently of the pose data (e.g. reopening an offline copy).
    const sources =
      resolve && new Map(manifest.parts.map((part) => [part, resolve(part.src, part)]));
    if (sources) cacheKey += '::' + JSON.stringify([...sources.values()]);
    if (loader) {
      if (!this.loaderIds.has(loader)) this.loaderIds.set(loader, this.nextLoaderId++);
      cacheKey += '::loader:' + this.loaderIds.get(loader);
    }

    // 0ms zero-latency hot-swap when switching back to a recently cached character
    const cachedIdx = this.rigCache.findIndex((c) => c.key === cacheKey);
    if (cachedIdx >= 0) {
      const [entry] = this.rigCache.splice(cachedIdx, 1);
      entry.renderConfig = renderConfig;
      this.rigCache.unshift(entry);
      this.activateRigEntry(entry, manifest);
      return;
    }

    const sorted = [...manifest.parts].sort((a, b) => a.zIndex - b.zIndex);
    const orderedGripIndices = sorted.some((p) => p.grip !== undefined)
      ? resolveGripOrder(
          sorted.map((meta, index) => ({ id: meta.id, grip: meta.grip, index }))
        ).map((node) => node.index)
      : [];
    const readImage = loader ?? loadImage;
    const images = await Promise.all(
      sorted.map((part) => readImage(sources?.get(part) ?? part.src))
    );
    // A newer selection can still be fetching its manifest. In that window
    // loadVersion alone cannot tell that this image batch was cancelled.
    if (signal?.aborted || this.disposed || this.contextLost || version !== this.loadVersion)
      return;

    const recheckIdx = this.rigCache.findIndex((c) => c.key === cacheKey);
    if (recheckIdx >= 0) {
      const [entry] = this.rigCache.splice(recheckIdx, 1);
      entry.renderConfig = renderConfig;
      this.rigCache.unshift(entry);
      this.activateRigEntry(entry, manifest);
      return;
    }

    const newParts: LoadedPart[] = [];
    const armArtL: number[] = [],
      armArtR: number[] = [];
    const newPartMap = new Map<string, LoadedPart>();
    const jawSamples =
      manifest.jawMesh && manifest.jawMesh.dropPx > 0
        ? jawMeshSamples(manifest.jawMesh, manifest.mouthCenter[0])
        : null;
    // The first layer of a role and side sways on the beat. Further layers of it (extra strands,
    // skirt panels, props) each get a phase of their own, so they do not all move as one.
    const leadLayers = new Set<string>();
    {
      const taken = new Set<string>();
      for (const meta of sorted) {
        const { role, side } = resolveRole(meta);
        const slot = `${role}/${side}`;
        if (!taken.has(slot)) leadLayers.add(meta.id);
        taken.add(slot);
      }
    }

    let pendingTex: WebGLTexture | null = null;
    let pendingVertexBuffer: WebGLBuffer | null = null;
    let pendingUvBuffer: WebGLBuffer | null = null;
    let pendingIndexBuffer: WebGLBuffer | null = null;
    let pendingWireIndexBuffer: WebGLBuffer | null = null;
    let pendingVao: WebGLVertexArrayObject | null = null;
    let pendingWireVao: WebGLVertexArrayObject | null = null;
    try {
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      for (let i = 0; i < sorted.length; i++) {
        const meta = sorted[i];
        const img = images[i];
        let alphaCache: AlphaMap | null | undefined;
        const alphaMap = () =>
          alphaCache === undefined ? (alphaCache = readAlpha(img)) : alphaCache;

        const resolved = resolveRole(meta);
        // The turned face outline is reshaped per row; give the face enough rows for the jaw.
        // A faired outline needs them closer, or the straight sides of the cells show in it.
        const faceMesh =
          resolved.role === Role.FACE_BASE && manifest.faceTurn
            ? manifest.faceTurn.fairOutline
              ? 56
              : 28
            : 0;
        // A mouth outline that keeps its width needs a vertex every pixel across the line.
        const lineMesh =
          renderConfig.mouthLine === true &&
          (resolved.role === Role.MOUTH_CAVITY || resolved.role === Role.MOUTH_POUT);
        const baseCols = Math.max(
          2,
          meta.meshCols,
          faceMesh,
          lineMesh ? Math.round(meta.bounds.w) : 0
        );
        const baseRows = Math.max(
          2,
          meta.meshRows,
          faceMesh,
          lineMesh ? Math.round(meta.bounds.h) : 0
        );
        if ((baseCols + 1) * (baseRows + 1) > 65535) {
          throw new Error(`Mesh exceeds the WebGL index limit for "${meta.id}"`);
        }
        const bustMode = classifyBustMode(resolved.role, meta, manifest.bust);
        let uBreaks: number[] | null = null;
        let vBreaks: number[] | null = null;
        const drape =
          renderConfig.backHairGlobe?.drapeDepth && resolved.role === Role.BACK_HAIR_WARP;
        if (drape && meta.globeLayer === 'base' && !meta.mesh && !meta.grip) {
          const alpha = alphaMap();
          if (alpha) {
            const focus = paintedGrid(alpha, baseCols, baseRows);
            uBreaks = focus.u;
            vBreaks = focus.v;
          }
        }
        if (bustMode === BustMode.SOFT && manifest.bust) {
          // Local mesh refinement: the authored grid is too coarse for a ~50px soft-body bulge,
          // so densify only the cells inside the chest band (~5 cells per radius).
          const bc = manifest.bust;
          const fine = Math.max(4, Math.min(bc.radius[0], bc.radius[1]) / 5);
          const ub = buildAxisBreaks(
            meta.bounds.x,
            meta.bounds.w,
            baseCols,
            Math.min(bc.left[0], bc.right[0]) - bc.radius[0],
            Math.max(bc.left[0], bc.right[0]) + bc.radius[0],
            fine
          );
          const vb = buildAxisBreaks(
            meta.bounds.y,
            meta.bounds.h,
            baseRows,
            Math.min(bc.left[1], bc.right[1]) - bc.radius[1],
            Math.max(bc.left[1], bc.right[1]) + bc.radius[1],
            fine
          );
          const extra = meta.grip ? 2 : 0;
          if ((ub.length + extra) * (vb.length + extra) <= 65535) {
            uBreaks = ub;
            vBreaks = vb;
          }
        }
        if (
          resolved.role === Role.FACE_BASE &&
          manifest.faceTurn?.fairOutline &&
          !meta.mesh &&
          !meta.grip
        ) {
          // The chin swings within its last few rows, so they lie closer still.
          const { y, h } = meta.bounds;
          vBreaks = refineAxisBreaks(
            Array.from({ length: baseRows + 1 }, (_, i) => i / baseRows),
            y,
            h,
            y + 0.84 * h,
            y + h,
            h / 160
          );
        }
        const headwear = renderConfig.headSolid?.headwear;
        const cap = headwear?.shape,
          seam = headwear?.join;
        if (
          cap &&
          seam &&
          !meta.mesh &&
          !meta.grip &&
          (meta.id === cap.part || meta.id === seam.part)
        ) {
          // The artwork is padded around both ends of the band. Keep the fine
          // rows on its narrow join, even with different source resolutions.
          const alpha = alphaMap();
          const focus = alpha && paintedGrid(alpha, baseCols, baseRows);
          const [sx, sy] = seam.at;
          const { x, y, w, h } = meta.bounds;
          const hat = meta.id === cap.part;
          const reach = seam.reach;
          const ub = focus?.u ?? Array.from({ length: baseCols + 1 }, (_, i) => i / baseCols);
          const vb = focus?.v ?? Array.from({ length: baseRows + 1 }, (_, i) => i / baseRows);
          const u = hat
            ? refineAxisBreaks(
                ub,
                x,
                w,
                sx - 0.22 * reach,
                sx + 0.44 * reach,
                Math.max(w / baseCols / 4, 0.055 * reach)
              )
            : ub;
          const v = refineAxisBreaks(
            vb,
            y,
            h,
            sy - 0.11 * reach,
            sy + (hat ? 0.44 : 1) * reach,
            Math.max(h / baseRows / 4, (hat ? 0.055 : 0.042) * reach)
          );
          if (u.length * v.length <= 65535) {
            uBreaks = u;
            vBreaks = v;
          }
        }
        const fittings = renderConfig.bodice;
        if (fittings && resolved.role === Role.BODY_INNER && !meta.mesh && !meta.grip) {
          const { x, y, w, h } = meta.bounds;
          const range = fittings.buckle[1] - fittings.neck[1];
          const cx = fittings.neck[0];
          const ub = buildAxisBreaks(
            x,
            w,
            baseCols,
            cx - 1.32 * range,
            cx + 1.32 * range,
            Math.max(w / baseCols / 6, range / 14)
          );
          const vb = buildAxisBreaks(
            y,
            h,
            baseRows,
            fittings.neck[1] - 0.9 * range,
            fittings.buckle[1] + range,
            Math.max(h / baseRows / 6, range / 14)
          );
          if (ub.length * vb.length <= 60000) {
            uBreaks = ub;
            vBreaks = vb;
          }
        }
        const collarTop = renderConfig.collarTop;
        if (collarTop !== undefined && resolved.role === Role.BODY_INNER) {
          // Rows every 3px through the neck, so the skin bends smoothly between the jaw
          // and the collar, whose edge stays on the line it is pinned to.
          const cy = collarTop * manifest.canvasHeight;
          vBreaks = refineAxisBreaks(
            vBreaks ?? Array.from({ length: baseRows + 1 }, (_, i) => i / baseRows),
            meta.bounds.y,
            meta.bounds.h,
            cy - 48,
            cy + 8,
            3
          );
        }
        if (meta.grip) {
          const { x, y, w, h } = meta.bounds;
          uBreaks = gripAxisBreaks(uBreaks, baseCols, x, w, meta.pivot[0], meta.grip.at[0]);
          vBreaks = gripAxisBreaks(vBreaks, baseRows, y, h, meta.pivot[1], meta.grip.at[1]);
        }
        const jawLayer =
          resolved.role === Role.FACE_BASE ||
          resolved.role === Role.FACE_EXTRA ||
          resolved.role === Role.NECK_SHADOW ||
          (resolved.role === Role.BODY_INNER && Boolean(manifest.faceTurn?.neckJoin));
        if (jawSamples && jawLayer && !meta.mesh) {
          const { x, y, w, h } = meta.bounds;
          const ub = addAxisSamples(uBreaks, baseCols, x, w, jawSamples.x);
          const vb = addAxisSamples(vBreaks, baseRows, y, h, jawSamples.y);
          if (ub.length * vb.length <= 65535) {
            uBreaks = ub;
            vBreaks = vb;
          }
        }
        const cols = uBreaks ? uBreaks.length - 1 : baseCols;
        const rows = vBreaks ? vBreaks.length - 1 : baseRows;
        // A custom mesh replaces the grid unless one of the part's effects works on grid rows.
        const meshReason = meta.mesh
          ? gridOnlyReason({
              faceTurnFace: faceMesh > 0,
              mouthLine: lineMesh,
              softBust: bustMode === BustMode.SOFT && !!manifest.bust,
              collarNeck: collarTop !== undefined && resolved.role === Role.BODY_INNER,
              grip:
                !!meta.grip ||
                sorted.some((q) => q.grip?.part === meta.id || q.grip?.part2 === meta.id),
            })
          : null;
        if (meshReason)
          console.warn(`Part "${meta.id}" keeps its grid (${meshReason}); its mesh is not used.`);
        const customMesh = meta.mesh && !meshReason ? meta.mesh : null;
        const vertCount = customMesh ? customMesh.vertices.length / 2 : (cols + 1) * (rows + 1);
        if (vertCount > 65535)
          throw new Error(`Mesh exceeds the WebGL index limit for "${meta.id}"`);

        const tex = gl.createTexture()!;
        pendingTex = tex;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        const sampling = samplingForGroup(renderConfig.sampling, meta.group);
        this.sampling.upload(gl, sampling);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);

        const basePositions = new Float32Array(vertCount * 2);
        const deformedPositions = new Float32Array(vertCount * 2);
        const uvs = new Float32Array(vertCount * 2);

        let vi = 0;
        if (customMesh) {
          const mv = customMesh.vertices;
          for (; vi < mv.length; vi += 2) {
            basePositions[vi] = deformedPositions[vi] = mv[vi];
            basePositions[vi + 1] = deformedPositions[vi + 1] = mv[vi + 1];
            uvs[vi] = (mv[vi] - meta.bounds.x) / meta.bounds.w;
            uvs[vi + 1] = (mv[vi + 1] - meta.bounds.y) / meta.bounds.h;
          }
        }
        for (let r = 0; r <= rows && !customMesh; r++) {
          const v = vBreaks ? vBreaks[r] : r / rows;
          const py = meta.bounds.y + v * meta.bounds.h;
          for (let c = 0; c <= cols; c++) {
            const u = uBreaks ? uBreaks[c] : c / cols;
            const px = meta.bounds.x + u * meta.bounds.w;
            basePositions[vi] = px;
            basePositions[vi + 1] = py;
            deformedPositions[vi] = px;
            deformedPositions[vi + 1] = py;
            uvs[vi] = u;
            uvs[vi + 1] = v;
            vi += 2;
          }
        }

        let indices = new Uint16Array(customMesh ? 0 : rows * cols * 6);
        let wireIndices = new Uint16Array(customMesh ? 0 : rows * cols * 10);
        if (customMesh) {
          indices = Uint16Array.from(customMesh.triangles);
          const edges = new Set<number>();
          const wire: number[] = [];
          const t = customMesh.triangles;
          for (let k = 0; k < t.length; k += 3) {
            for (const [a, b] of [
              [t[k], t[k + 1]],
              [t[k + 1], t[k + 2]],
              [t[k + 2], t[k]],
            ]) {
              const key = Math.min(a, b) * 65536 + Math.max(a, b);
              if (!edges.has(key)) {
                edges.add(key);
                wire.push(a, b);
              }
            }
          }
          wireIndices = Uint16Array.from(wire);
        }
        let ii = 0;
        let wi = 0;
        for (let r = 0; r < rows && !customMesh; r++) {
          for (let c = 0; c < cols; c++) {
            const tl = r * (cols + 1) + c;
            const tr = tl + 1;
            const bl = tl + (cols + 1);
            const br = bl + 1;
            indices[ii++] = tl;
            indices[ii++] = bl;
            indices[ii++] = tr;
            indices[ii++] = tr;
            indices[ii++] = bl;
            indices[ii++] = br;
            wireIndices[wi++] = tl;
            wireIndices[wi++] = tr;
            wireIndices[wi++] = tr;
            wireIndices[wi++] = br;
            wireIndices[wi++] = br;
            wireIndices[wi++] = bl;
            wireIndices[wi++] = bl;
            wireIndices[wi++] = tl;
            wireIndices[wi++] = tr;
            wireIndices[wi++] = bl;
          }
        }

        // CRITICAL: Unbind any active VAO (e.g. previous character's last-drawn part such as ahoge)
        // before binding ELEMENT_ARRAY_BUFFER, otherwise WebGL2 writes the new indexBuffer/wireIndexBuffer
        // directly into the still-bound VAO and corrupts it when switching characters back!
        gl.bindVertexArray(null);
        this.cachedVao = null;

        const vertexBuffer = gl.createBuffer()!;
        pendingVertexBuffer = vertexBuffer;
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, deformedPositions, gl.DYNAMIC_DRAW);

        const uvBuffer = gl.createBuffer()!;
        pendingUvBuffer = uvBuffer;
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

        const indexBuffer = gl.createBuffer()!;
        pendingIndexBuffer = indexBuffer;
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
        const alpha =
          sampling &&
          !customMesh &&
          meta.bounds.w * meta.bounds.h >= 13000 &&
          meta.id !== renderConfig.cordBridge?.part &&
          meta.id !== renderConfig.lipSeam?.lip &&
          meta.id !== renderConfig.lipSeam?.cavity
            ? alphaMap()
            : null;
        const subset = alpha && paintedCells(alpha, meta.bounds, uvs, indices);
        if (subset) {
          gl.bufferData(
            gl.ELEMENT_ARRAY_BUFFER,
            indices.byteLength + subset.byteLength,
            gl.STATIC_DRAW
          );
          gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, indices);
          gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, indices.byteLength, subset);
        } else gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

        const wireIndexBuffer = gl.createBuffer()!;
        pendingWireIndexBuffer = wireIndexBuffer;
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireIndices, gl.STATIC_DRAW);

        // Pre-bind triangle VAO & wireframe VAO to eliminate per-draw attrib setup overhead
        const vao = gl.createVertexArray()!;
        pendingVao = vao;
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);

        const wireVao = gl.createVertexArray()!;
        pendingWireVao = wireVao;
        gl.bindVertexArray(wireVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuffer);
        gl.bindVertexArray(null);

        const rootX = meta.pivot[0];
        const rootY = meta.pivot[1];
        const opacityBlends = (manifest.blends ?? []).flatMap((b) =>
          b.parts
            .filter((t) => t.part === meta.id)
            .map((t) => ({ param: b.param, keys: b.keys, values: t.opacity }))
        );
        if (manifest.armSwing?.keepInFrame && resolved.role === Role.ARM_LIMB) {
          // Edge pixels of the arm art (canvas px), for the keep-in-frame swing limit.
          const al = alphaMap();
          if (al) {
            const pts = resolved.side >= 0 ? armArtL : armArtR;
            const at = (x: number, y: number) =>
              x >= 0 && y >= 0 && x < al.w && y < al.h && al.data[y * al.w + x] > 24;
            for (let ty = 0; ty < al.h; ty++)
              for (let tx = 0; tx < al.w; tx++) {
                if (
                  !at(tx, ty) ||
                  (at(tx - 1, ty) && at(tx + 1, ty) && at(tx, ty - 1) && at(tx, ty + 1))
                )
                  continue;
                pts.push(
                  meta.bounds.x + ((tx + 0.5) / al.w) * meta.bounds.w,
                  meta.bounds.y + ((ty + 0.5) / al.h) * meta.bounds.h
                );
              }
          }
        }
        const vertexBlendSpecs = (manifest.blends ?? []).flatMap((b) =>
          b.parts
            .filter((t) => t.part === meta.id && t.shapes)
            .map((t) => {
              let shapes = t.shapes!;
              if (
                shapes.some((sh) => sh.offsets) &&
                (!customMesh || customMesh.hash !== t.meshHash)
              ) {
                console.warn(
                  `Blend "${b.id}" has raw vertex offsets for "${meta.id}", which is not drawn on that mesh; only its brushes apply.`
                );
                shapes = shapes.map((sh) => ({ brushes: sh.brushes }));
              }
              return { param: b.param, keys: b.keys, shapes };
            })
        );
        const loaded: LoadedPart = {
          meta: { ...meta },
          blendOpacity: opacityBlends.length ? opacityBlends : null,
          vertexBlendSpecs: vertexBlendSpecs.length ? vertexBlendSpecs : null,
          vertexBlends: null,
          vertexOffset: null,
          cavityTongue: resolved.role === Role.MOUTH_CAVITY && isCavityTongueName(meta.id),
          head9AxisDeformerChain: [],
          role: resolved.role,
          bustMode,
          bustAnchorX: meta.bounds.x + meta.bounds.w * 0.5,
          bustAnchorY: meta.bounds.y + meta.bounds.h * 0.75,
          sideSign: resolved.side,
          isBowHead: meta.id.startsWith('bow_head_'),
          isNeckSubPart: meta.id.includes('neck'),
          isIrisGlow: meta.id.includes('iris_glow'),
          isTailGlow: meta.id.includes('whale_tail_glow'),
          isSkirtPanel: meta.id.startsWith('skirt_panel_'),
          isSkirtRibbon: meta.id.startsWith('skirt_ribbon_'),
          isBackLayer: meta.id.endsWith('_back'),
          hashPhase:
            resolved.role === Role.TWINTAIL ||
            resolved.role === Role.PROP_HAND ||
            leadLayers.has(meta.id)
              ? 0
              : hashIdToPhase(meta.id),
          rootX,
          rootY,
          texture: tex,
          sampling,
          vertexBuffer,
          uvBuffer,
          indexBuffer,
          wireIndexBuffer,
          vao,
          wireVao,
          indexCount: indices.length,
          paintedCount: subset?.length ?? indices.length,
          triangles: indices,
          wireIndexCount: wireIndices.length,
          basePositions,
          deformedPositions,
          jawReference: jawLayer && !customMesh ? new Float32Array(deformedPositions.length) : null,
          uvs,
          grid: { positions: deformedPositions, cols, rows, uBreaks, vBreaks, ...meta.bounds },
          alpha:
            faceMesh ||
            (renderConfig.lashBend === true && resolved.role === Role.EYE_SCLERA) ||
            (resolved.role === Role.BODY_INNER && (manifest.faceTurn?.shape?.neckHang ?? 0) > 0) ||
            (lineMesh && (meta.id === 'mouth_cavity' || resolved.role === Role.MOUTH_POUT)) ||
            (renderConfig.backHairGlobe !== undefined &&
              resolved.role === Role.BACK_HAIR_WARP &&
              !meta.globeLayer &&
              !(drape && meta.strand))
              ? alphaMap()
              : null,
          drapeWeights: meta.drape ? bindDrape(meta.drape, uvs) : null,
          mouthLine: null,
          globeW: null,
          strand: null,
          strandAt: null,
          tuftFrame: isTuftHairPart(resolved.role, meta.hairMode, rootY, meta.bounds)
            ? resolveTuftFrame(rootX, rootY, meta.bounds)
            : null,
          liveOpacity: meta.opacity,
          liveLedGlow: 0,
          liveCheekBlush: 0,
          liveSparkleBoost: 0,
          needsDeform: true,
          glued: false,
          bufferDirty: true,
          lastMetaOpacity: meta.opacity,
        };
        sampleVertexBlends(loaded);
        newParts.push(loaded);
        newPartMap.set(meta.id, loaded);
        pendingTex = null;
        pendingVertexBuffer = null;
        pendingUvBuffer = null;
        pendingIndexBuffer = null;
        pendingWireIndexBuffer = null;
        pendingVao = null;
        pendingWireVao = null;
      }
    } catch (err) {
      if (pendingVao) gl.deleteVertexArray(pendingVao);
      if (pendingWireVao) gl.deleteVertexArray(pendingWireVao);
      if (pendingTex) gl.deleteTexture(pendingTex);
      if (pendingVertexBuffer) gl.deleteBuffer(pendingVertexBuffer);
      if (pendingUvBuffer) gl.deleteBuffer(pendingUvBuffer);
      if (pendingIndexBuffer) gl.deleteBuffer(pendingIndexBuffer);
      if (pendingWireIndexBuffer) gl.deleteBuffer(pendingWireIndexBuffer);
      this.releaseParts(newParts);
      throw err;
    }

    let newEntry: CachedRigEntry;
    try {
      gl.bindVertexArray(null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);

      if (renderConfig.mouthLine === true) measureMouthLines(newParts, newPartMap);

      // Nested deformer tree: every part bound to a deformer is moved by that deformer and
      // all of its ancestors.
      const head9AxisDeformers: LoadedHead9AxisDeformer[] = [];
      if (manifest.head9Axis?.deformers) {
        const indexById = new Map<string, number>();
        const parentIndex: number[] = [];
        for (const def of manifest.head9Axis.deformers) {
          indexById.set(def.id, head9AxisDeformers.length);
          parentIndex.push(def.parent !== undefined ? (indexById.get(def.parent) ?? -1) : -1);
          const n = head9AxisDeformerPointCount(def);
          const cubic = def.type !== 'rotation' && !def.lattice;
          head9AxisDeformers.push({
            state: createHead9AxisDeformerState(def, parentIndex[parentIndex.length - 1]),
            rotation: def.type === 'rotation',
            rot: new Float32Array([0, 1]),
            sampleDx: cubic ? new Float32Array(16) : null,
            sampleDy: cubic ? new Float32Array(16) : null,
            id: def.id,
            cols: def.lattice ? def.lattice[0] : 0,
            rows: def.lattice ? def.lattice[1] : 0,
            zeros: new Float32Array(n),
            bounds: def.bounds,
            invW: 1 / Math.max(1e-6, def.bounds.w),
            invH: 1 / Math.max(1e-6, def.bounds.h),
            gridSet: def,
            keyforms: compileKeyforms(def.keyforms ?? legacyPosesToKeyforms(def), n),
            blends: [],
            blendDx: new Float32Array(n),
            blendDy: new Float32Array(n),
            blendRot: new Float32Array([0, 1]),
            liveDx: new Float32Array(n),
            liveDy: new Float32Array(n),
            active: false,
          });
        }
        for (const blend of manifest.blends ?? []) {
          for (const t of blend.deformers) {
            const target = head9AxisDeformers[t.deformer];
            if (target) target.blends.push(compileKeyforms(t.keyforms, target.blendDx.length));
          }
        }
        manifest.head9Axis.deformers.forEach((def, di) => {
          for (const partId of def.parts) {
            const part = newPartMap.get(partId);
            if (!part) continue;
            const chain: number[] = [];
            for (let k = di; k >= 0 && chain.length < 32; k = parentIndex[k]) chain.push(k);
            part.head9AxisDeformerChain = chain;
          }
        });
      }

      const lashThroughParts = newParts.filter(
        (p) =>
          p.role === Role.EYE_LASHES_UPPER ||
          p.role === Role.EYE_CREASE ||
          p.role === Role.EYE_CLOSED
      );
      const browParts = newParts.filter((p) => p.role === Role.BROW);
      const hatShape = renderConfig.headSolid?.headwear?.shape;
      const layers: LayerSets = {
        brim: hatShape?.contact ? newParts.filter((p) => p.meta.id === hatShape.part) : [],
        crown: hatShape?.contact
          ? newParts.filter(
              (p) =>
                p.role === Role.FACE_BASE ||
                p.role === Role.HAIR_BANGS ||
                (p.role === Role.HAIR_SIDE && p.meta.group === 'hair')
            )
          : [],
        fringe: newParts.filter((p) => p.role === Role.HAIR_BANGS),
        pout: newParts.filter((p) => p.role === Role.MOUTH_POUT),
        cavity: newParts.filter(
          (p) => p.role === Role.MOUTH_CAVITY && !p.cavityTongue && !p.meta.maskOnly
        ),
        tongue: newParts.filter((p) => p.role === Role.MOUTH_TONGUE || p.cavityTongue),
        tongueOut: newParts.filter((p) => p.role === Role.MOUTH_TONGUE_OUT),
        backHairCasters: newParts.filter(
          (p) =>
            p.role === Role.FACE_BASE || p.role === Role.HAIR_SIDE || p.role === Role.HAIR_BANGS
        ),
        backHairUnder: newParts.filter(
          (p) =>
            p.role === Role.BACK_HAIR_WARP &&
            p.meta.globeLayer !== 'fill' &&
            p.meta.globeLayer !== 'line'
        ),
        backHairLast: newParts.filter((p) => p.role === Role.BACK_HAIR_WARP).pop() ?? null,
        backHairDome: newParts.find((p) => p.meta.globeLayer === 'behind') ?? null,
        strands: [],
      };
      const strandMap = buildStrands(
        new Map(
          newParts.flatMap((p) => (p.meta.strand ? [[p.meta.id, p.meta.strand] as const] : []))
        )
      );
      layers.strands.push(...strandMap.values());
      for (const p of newParts) {
        const strand = strandMap.get(p.meta.id);
        if (!strand) continue;
        p.strand = strand;
        this.bindStrand(p, manifest, renderConfig);
      }
      const hasIndependentPupilsL = newParts.some(
        (p) => p.role === Role.EYE_PUPIL && p.sideSign > 0
      );
      const hasIndependentPupilsR = newParts.some(
        (p) => p.role === Role.EYE_PUPIL && p.sideSign < 0
      );
      const anchors = computeUnifiedAnchors(manifest, newParts, newPartMap);
      for (const p of newParts) {
        if (p.role === Role.ARM_LIMB && p.isBackLayer && !p.meta.drape) {
          const isLeftArm = p.sideSign >= 0;
          const armTopY = isLeftArm
            ? anchors.hasArmL
              ? anchors.armLTopY
              : p.meta.bounds.y
            : anchors.hasArmR
              ? anchors.armRTopY
              : p.meta.bounds.y;
          const armH = isLeftArm
            ? anchors.hasArmL
              ? anchors.armLH
              : Math.max(1, p.meta.bounds.h)
            : anchors.hasArmR
              ? anchors.armRH
              : Math.max(1, p.meta.bounds.h);
          p.drapeWeights = buildAutoBackSleeveDrapeWeights(
            p.basePositions,
            p.meta.bounds,
            armTopY,
            armH
          );
        }
      }
      const glues = (manifest.glue ?? [])
        .map((g) => buildGlue(g, newPartMap))
        .filter((g): g is LiveGlue => g !== null);
      const armSwing = manifest.armSwing ?? DEFAULT_ARM_SWING;
      const armOutLimit: [number, number] = [Infinity, Infinity];
      if (armSwing.keepInFrame) {
        // The swing reaches at most ~0.26 rad beyond `out` with breathing and cloth sway added.
        const maxA = armSwing.out + 0.3;
        if (anchors.hasArmL && armArtL.length)
          armOutLimit[0] = outwardSwingLimit(
            armArtL,
            [anchors.armLRootX, anchors.armLRootY],
            'L',
            manifest.canvasWidth,
            maxA
          );
        if (anchors.hasArmR && armArtR.length)
          armOutLimit[1] = outwardSwingLimit(
            armArtR,
            [anchors.armRRootX, anchors.armRRootY],
            'R',
            manifest.canvasWidth,
            maxA
          );
      }

      const gripParts = orderedGripIndices.map((idx) => newParts[idx]);
      const newEntryBuilt: CachedRigEntry = {
        glues,
        armSwing,
        armOutLimit,
        key: cacheKey,
        manifest,
        renderConfig,
        parts: newParts,
        partMap: newPartMap,
        layers,
        lashThroughParts,
        browParts,
        gripParts,
        head9AxisDeformers,
        hasIndependentPupilsL,
        hasIndependentPupilsR,
        anchors,
      };
      newEntry = newEntryBuilt;
    } catch (err) {
      this.releaseParts(newParts);
      throw err;
    }

    this.rigCache.unshift(newEntry);
    while (this.rigCache.length > MAX_RIG_CACHE) {
      const evicted = this.rigCache.pop()!;
      this.releaseParts(evicted.parts);
    }

    this.activateRigEntry(newEntry, manifest);
  }

  /**
   * Moves / resizes one loaded part in place (no texture reload): rebuilds its rest-pose grid from
   * the stored UVs and re-roots its pivot. Used for live placement of user-attached accessories.
   */
  /** Rest and deformed mesh vertices of a loaded part, in rig pixels (read-only views, updated by render()). */
  public getPartPositions(partId: string): { base: Float32Array; deformed: Float32Array } | null {
    const part = this.partMap.get(partId);
    return part ? { base: part.basePositions, deformed: part.deformedPositions } : null;
  }

  /** The part's triangles as drawn: vertex index triples into getPartPositions' arrays. */
  public getPartTriangles(partId: string): Uint16Array | null {
    return this.partMap.get(partId)?.triangles ?? null;
  }

  /** A part's opacity in the last rendered frame (after expressions, eye/mouth layer swaps, angle fades). */
  public getPartLiveOpacity(partId: string): number | null {
    const part = this.partMap.get(partId);
    return part ? (part.meta.visible ? part.liveOpacity : 0) : null;
  }

  private bindStrand(p: LoadedPart, manifest: RigManifest, config: CharacterRenderConfig): void {
    const strand = p.strand;
    if (!strand) return;
    const at = new Float32Array(p.basePositions.length / 2);
    for (let k = 0; k < at.length; k++)
      at[k] = strand.locate(p.basePositions[2 * k], p.basePositions[2 * k + 1]);
    p.strandAt = at;
    if (config.backHairGlobe?.drapeDepth && manifest.faceTurn && config.headSolid) {
      const span = Math.hypot(
        manifest.eyeLCenter[0] - manifest.eyeRCenter[0],
        manifest.eyeLCenter[1] - manifest.eyeRCenter[1]
      );
      if (span > 0) strand.bindGrid(p.basePositions, at, p.grid.cols, p.grid.rows, span);
    }
  }

  public updatePartGeometry(
    partId: string,
    bounds: PartRect,
    pivot: readonly [number, number]
  ): boolean {
    const part = this.partMap.get(partId);
    if (!part) return false;
    part.meta.bounds = { x: bounds.x, y: bounds.y, w: bounds.w, h: bounds.h };
    part.grid = { ...part.grid, ...part.meta.bounds };
    part.meta.pivot = [pivot[0], pivot[1]];
    part.rootX = pivot[0];
    part.rootY = pivot[1];
    const base = part.basePositions;
    const uvs = part.uvs;
    for (let i = 0; i < base.length; i += 2) {
      base[i] = bounds.x + uvs[i] * bounds.w;
      base[i + 1] = bounds.y + uvs[i + 1] * bounds.h;
    }
    if (part.strand && this.manifest) this.bindStrand(part, this.manifest, this.renderConfig);
    sampleVertexBlends(part);
    for (const g of this.glues) {
      if (g.a === part || g.b === part)
        g.pairs = gluePairs(g.a.basePositions, g.b.basePositions, g.spec.near, g.spec.within);
    }
    part.bustAnchorX = bounds.x + bounds.w * 0.5;
    part.bustAnchorY = bounds.y + bounds.h * 0.75;
    const bustMode = classifyBustMode(part.role, part.meta, this.manifest?.bust ?? null);
    part.bustMode = bustMode === BustMode.SOFT ? BustMode.RIGID : bustMode;
    part.needsDeform = true;
    part.bufferDirty = true;
    if (this.fMouthLine && (part.role === Role.MOUTH_CAVITY || part.role === Role.MOUTH_POUT)) {
      measureMouthLines(this.parts, this.partMap);
      for (const p of this.parts) if (p.mouthLine) p.needsDeform = true;
    }
    if (part.role === Role.TWINTAIL || part.role === Role.HEAD_FIN || part.role === Role.CAT_EAR) {
      this.refreshAppendageAnchors(part.role, part.sideSign);
    }
    if (part.role === Role.HAIR_BANGS || part.role === Role.HAIR_SIDE) {
      part.tuftFrame = isTuftHairPart(part.role, part.meta.hairMode, part.rootY, part.meta.bounds)
        ? resolveTuftFrame(part.rootX, part.rootY, part.meta.bounds)
        : null;
    }
    if (
      part.role === Role.WHALE_TAIL ||
      part.role === Role.SKIRT_PLEATED ||
      part.role === Role.CLOTH_SWAY
    ) {
      this.refreshClothAnchors();
    }
    if (part.role === Role.ARM_LIMB) {
      this.refreshArmAnchorsAndDrape(part.sideSign);
    }
    if (part.role === Role.PROP_HAND) {
      this.refreshPropHandAnchors();
    }
    this.lastParamsValid = false;
    return true;
  }

  /** Visibility or geometry changes the shared root, axis, and span for grouped appendages. */
  private refreshAppendageAnchors(changedRole?: RigRole, changedSideSign?: number): void {
    if (!this.anchors) return;
    const appendages = computeAppendageFrames(this.parts);
    this.anchors.appendages = appendages;
    const finL = appendages.headFin.L;
    const finR = appendages.headFin.R;
    this.anchors.hasHeadFinL = Boolean(finL);
    this.anchors.headFinLRootX = finL ? finL.rootX : 0;
    this.anchors.headFinLRootY = finL ? finL.rootY : 0;
    this.anchors.hasHeadFinR = Boolean(finR);
    this.anchors.headFinRRootX = finR ? finR.rootX : 0;
    this.anchors.headFinRRootY = finR ? finR.rootY : 0;
    const changedBucket = changedSideSign !== undefined ? sideBucketOf(changedSideSign) : undefined;
    for (const p of this.parts) {
      if (p.role !== Role.TWINTAIL && p.role !== Role.HEAD_FIN && p.role !== Role.CAT_EAR) continue;
      if (changedRole !== undefined && p.role !== changedRole) continue;
      if (changedBucket !== undefined && sideBucketOf(p.sideSign) !== changedBucket) continue;
      p.needsDeform = true;
    }
  }

  /** Visibility or geometry changes the shared frame for layered cloth and split tails. */
  private refreshClothAnchors(): void {
    if (!this.anchors || !this.manifest) return;
    this.anchors.tailSpines = computeTailSpineSet(
      this.parts,
      this.partMap,
      this.manifest.canvasWidth,
      this.manifest.canvasHeight
    );
    Object.assign(this.anchors, computeUnifiedSkirtBounds(this.parts, this.partMap));
    for (const p of this.parts) {
      if (
        p.role === Role.WHALE_TAIL ||
        p.role === Role.SKIRT_PLEATED ||
        p.role === Role.CLOTH_SWAY
      ) {
        p.needsDeform = true;
      }
    }
  }

  /** Visibility or geometry changes the shared lead pivot per ungripped hand-prop slot. */
  private refreshPropHandAnchors(): void {
    if (!this.anchors || !this.manifest) return;
    this.anchors.propHandSlots = computePropHandSlotSet(
      this.parts,
      this.anchors.headBase0X,
      this.manifest.canvasWidth
    );
    for (const p of this.parts) {
      if (p.role === Role.PROP_HAND) p.needsDeform = true;
    }
  }

  /** Recomputes unified arm anchors and auto-synthesized back-sleeve drape weights after arm geometry edits. */
  private refreshArmAnchorsAndDrape(changedSideSign: number): void {
    if (!this.anchors) return;
    const armL = resolveArmAnchor(this.parts, this.partMap, 'L');
    const armR = resolveArmAnchor(this.parts, this.partMap, 'R');
    this.anchors.hasArmL = Boolean(armL);
    this.anchors.armLRootX = armL ? armL.rootX : 0;
    this.anchors.armLRootY = armL ? armL.rootY : 0;
    this.anchors.armLTopY = armL ? armL.meta.bounds.y : 0;
    this.anchors.armLH = armL ? Math.max(1, armL.meta.bounds.h) : 1;
    this.anchors.hasArmR = Boolean(armR);
    this.anchors.armRRootX = armR ? armR.rootX : 0;
    this.anchors.armRRootY = armR ? armR.rootY : 0;
    this.anchors.armRTopY = armR ? armR.meta.bounds.y : 0;
    this.anchors.armRH = armR ? Math.max(1, armR.meta.bounds.h) : 1;
    const isChangedLeft = changedSideSign >= 0;
    for (const p of this.parts) {
      if (p.role !== Role.ARM_LIMB) continue;
      const isLeft = p.sideSign >= 0;
      if (isLeft !== isChangedLeft) continue;
      if (p.isBackLayer && !p.meta.drape) {
        const armTopY = isLeft
          ? this.anchors.hasArmL
            ? this.anchors.armLTopY
            : p.meta.bounds.y
          : this.anchors.hasArmR
            ? this.anchors.armRTopY
            : p.meta.bounds.y;
        const armH = isLeft
          ? this.anchors.hasArmL
            ? this.anchors.armLH
            : Math.max(1, p.meta.bounds.h)
          : this.anchors.hasArmR
            ? this.anchors.armRH
            : Math.max(1, p.meta.bounds.h);
        p.drapeWeights = buildAutoBackSleeveDrapeWeights(
          p.basePositions,
          p.meta.bounds,
          armTopY,
          armH
        );
      }
      p.needsDeform = true;
    }
  }

  public updatePartState(partStates: Record<string, { visible: boolean; opacity: number }>): void {
    let refreshCloth = false;
    let refreshAppendages = false;
    let refreshPropHand = false;
    let anyAnimProp = false;
    for (const p of this.parts) {
      const st = partStates[p.meta.id];
      if (st) {
        const toggled = p.meta.visible !== st.visible;
        const faded = p.meta.opacity !== st.opacity;
        if (toggled) {
          p.meta.visible = st.visible;
          if (
            p.role === Role.WHALE_TAIL ||
            p.role === Role.SKIRT_PLEATED ||
            p.role === Role.CLOTH_SWAY
          )
            refreshCloth = true;
          if (p.role === Role.TWINTAIL || p.role === Role.HEAD_FIN || p.role === Role.CAT_EAR)
            refreshAppendages = true;
          if (p.role === Role.PROP_HAND) refreshPropHand = true;
          if (st.visible) p.needsDeform = true;
          else this.lastParamsValid = false;
        }
        if (faded) {
          p.meta.opacity = st.opacity;
          p.needsDeform = true;
        }
        // The tongue and pout are planned from mouth layers and any mask clipping a pout.
        if (
          (toggled || faded) &&
          (isMouthRole(p.role) || this.layers.pout.some((pout) => pout.meta.clipBy === p.meta.id))
        ) {
          this.lastParamsValid = false;
        }
      }
      if (p.meta.visible && p.role === Role.PROP_FLOAT) {
        anyAnimProp = true;
      }
    }
    if (refreshCloth) {
      this.refreshClothAnchors();
      this.lastParamsValid = false;
    }
    if (refreshAppendages) {
      this.refreshAppendageAnchors();
      this.lastParamsValid = false;
    }
    if (refreshPropHand) {
      this.refreshPropHandAnchors();
      this.lastParamsValid = false;
    }
    this.hasVisibleAnimatedProp = anyAnimProp;
  }

  private shouldDeformFrame(p: ParamValues): boolean {
    const lp = this.lastParams;
    let changed = !this.lastParamsValid;

    if (changed) {
      for (let i = 0; i < PARAM_KEYS.length; i++) lp[i] = paramOrRest(p, i);
      this.lastParamsValid = true;
    } else {
      const eps = 1e-5;
      for (let i = 0; i < PARAM_KEYS.length; i++) {
        const val = paramOrRest(p, i);
        if (Math.abs(val - lp[i]) > eps) {
          lp[i] = val;
          changed = true;
        }
      }
    }

    return (
      changed ||
      p.ParamEyeStarry > 0.001 ||
      Math.abs(p.ParamTailSway) > 0.002 ||
      this.hasVisibleAnimatedProp
    );
  }

  /** How far this eye's layers travel with the gaze: the rig's own figures, or the defaults for its kind of eye. */
  private gazeTravelFor(leftEye: boolean): Readonly<EyeGazeConfig> {
    return gazeTravel(
      this.renderConfig.eyeGaze,
      leftEye ? this.hasIndependentPupilsL : this.hasIndependentPupilsR
    );
  }

  private rotate2DInPlace(x: number, y: number, px: number, py: number, rad: number): void {
    if (rad === 0) {
      this.tmpX = x;
      this.tmpY = y;
      return;
    }
    let c: number;
    let s: number;
    if (rad === this.lastRotRad) {
      c = this.lastRotCos;
      s = this.lastRotSin;
    } else {
      c = Math.cos(rad);
      s = Math.sin(rad);
      this.lastRotRad = rad;
      this.lastRotCos = c;
      this.lastRotSin = s;
    }
    const dx = x - px;
    const dy = y - py;
    this.tmpX = px + dx * c - dy * s;
    this.tmpY = py + dx * s + dy * c;
  }

  private rotate2DCosSinInPlace(
    x: number,
    y: number,
    px: number,
    py: number,
    c: number,
    s: number
  ): void {
    const dx = x - px;
    const dy = y - py;
    this.tmpX = px + dx * c - dy * s;
    this.tmpY = py + dx * s + dy * c;
  }

  /**
   * Local bust mesh-deformation field, evaluated in rest-pose canvas space.
   *
   * Two elliptical soft-body regions (L/R) with a C1 (1 − d²)² falloff that reaches exactly zero
   * at the rim, so the deformed patch stays welded to the untouched torso. Each region:
   *  - translates by the physics offset, weighted toward the lower curve (the upper slope is
   *    tethered to the rib cage), and
   *  - squashes/stretches about its centre with ~constant area (sag = taller & narrower).
   * Every torso layer samples this same field, so shirt, jacket, straps and skin move as one.
   */
  private applyBustFieldInPlace(x: number, y: number): void {
    let sdx = 0;
    let sdy = 0;
    let wsum = 0;
    for (let side = 0; side < 2; side++) {
      const cx = side === 0 ? this.fBustLX : this.fBustRX;
      const cy = side === 0 ? this.fBustLY : this.fBustRY;
      const lx = (x - cx) * this.fBustInvRx;
      const ly = (y - cy) * this.fBustInvRy;
      const d2 = lx * lx + ly * ly;
      if (d2 >= 1) continue;
      const f = 1 - d2;
      const w = f * f;
      const tRaw = (ly + 1) / 1.6;
      const t = tRaw <= 0 ? 0 : tRaw >= 1 ? 1 : tRaw;
      const hang = 0.35 + 0.65 * t * t * (3 - 2 * t);
      const wh = w * hang;
      sdx += this.fBustDX * wh - lx * this.fBustRx * this.fBustSquash * 0.5 * wh;
      sdy += this.fBustDY * wh + ly * this.fBustRy * this.fBustSquash * wh;
      wsum += w;
    }
    if (wsum > 1) {
      sdx /= wsum;
      sdy /= wsum;
    }
    this.tmpX = x + sdx;
    this.tmpY = y + sdy;
  }

  private evalBodyPointInPlace(
    xIn: number,
    yIn: number,
    depthParallax: number,
    applyBreathLift: boolean,
    atNeckJoint = false
  ): void {
    const uwRaw = (this.fBodyPivotY - yIn) / this.fUpperSpan;
    const uw = uwRaw < 0 ? 0 : uwRaw > 1.05 ? 1.05 : uwRaw;
    let chest = 0;
    if (this.poseSpan) {
      const t = Math.min(1, Math.max(0, 1 - (yIn - this.fNeckBase0Y) / (4.6 * this.poseSpan)));
      chest = t * t * (3 - 2 * t);
    }
    // A body turn swings the torso under the neck; it does not carry the head sideways.
    let nx = xIn + this.fBx * 16 * uw * depthParallax * (1 - chest);
    let lift = this.fBy * 8.5 * uw;
    if (this.poseSpan) {
      const t = Math.min(1, uw / BODY_UPPER),
        upper = t * t * (3 - 2 * t);
      lift = this.poseSpan * upper * this.bodyShift.liftCoeff;
    }
    let ny = yIn - lift * depthParallax - (applyBreathLift ? this.fBreath * 7.2 * uw : 0);
    nx = this.fBodyPivotX + (nx - this.fBodyPivotX) * (1 - this.bodyShift.squeezeX * uw);
    const torso = this.poseSpan ? this.renderConfig.torsoTurn : undefined;
    if (torso && chest > 0) {
      // The upper torso turns as a cylinder around the spine: the front of the chest moves
      // toward the turn, its outline at the shoulders holds, and layers standing in front
      // (collar, bow) move further by their depth. The collarbones tip: near side down.
      // The fitted collar starts bending above the choker. Keep its extra
      // forward travel off the neck joint shared by the face, hair and hat.
      const fitted = !atNeckJoint && !!this.renderConfig.bodice;
      const half = (fitted ? 2.46 : 2.2) * this.poseSpan;
      const lat = Math.max(-1, Math.min(1, (xIn - this.fNeckBase0X) / half));
      // The neck rises from the spine, near the cylinder's axis: it stays, and the turn
      // starts at the collar.
      const c = Math.max(
        0,
        Math.min(
          1,
          (yIn - this.fNeckCollarY + (fitted ? 0.34 : 0) * this.poseSpan) /
            ((fitted ? 1.49 : 0.5) * this.poseSpan)
        )
      );
      const w = chest * c * c * (3 - 2 * c);
      const front = fitted ? upperChest(lat) : Math.sqrt(1 - lat * lat);
      nx += this.fBx * torso.front * this.poseSpan * front * w * depthParallax;
      ny -= this.fBx * torso.clavicle * this.poseSpan * lat * w;
    }
    if (this.poseSpan) {
      // Shared coordinates keep the collar, shoulder seams and arm roots together.
      const lateral = xIn - this.fNeckBase0X;
      nx += (chest * lateral * this.shoulderLift * 0.14) / this.poseSpan;
      ny += chest * (this.shoulderSlope * lateral - this.shoulderLift);
    }
    const uwRoll = 0.32 + 0.68 * uw;
    const rollTheta = this.bodyShift.rollFactor * (uwRoll < 1 ? uwRoll : 1);
    this.rotate2DInPlace(nx, ny, this.fBodyPivotX, this.fBodyPivotY, rollTheta);
  }

  private applyHeadTransformInPlace(
    x: number,
    y: number,
    _depthParallaxX: number,
    _depthParallaxY: number,
    _perspScale: number,
    facialFeature = false
  ): void {
    // Deformers act on the vertex after its own local motion (blink, mouth, gaze).
    // The first head transform of a vertex receives exactly that local, head-space position.
    if (!this.h9LocalSet) {
      this.h9LocalX = x;
      this.h9LocalY = y;
      this.h9LocalSet = true;
    }
    if (this.skull.active) {
      this.skull.project(x, y, this.skullRole, facialFeature);
      const dx = this.skull.x - this.fHeadBase0X;
      const dy = this.skull.y - this.fHeadBase0Y;
      this.tmpX = this.fLiveHeadPivotX + dx * this.fCosHeadRoll - dy * this.fSinHeadRoll;
      this.tmpY = this.fLiveHeadPivotY + dx * this.fSinHeadRoll + dy * this.fCosHeadRoll;
      return;
    }
    projectSimpleHeadPointPrecomputed(
      x,
      y,
      this.fHeadBase0X,
      this.fHeadBase0Y,
      this.skull.simpleSpan,
      this.skull.simpleCosYaw,
      this.skull.simpleSinYaw,
      this.skull.simplePitch,
      this.skull.simpleDepth,
      this.xy
    );
    const rx = this.xy[0] - this.fHeadBase0X;
    const ry = this.xy[1] - this.fHeadBase0Y;
    this.tmpX = this.fLiveHeadPivotX + rx * this.fCosHeadRoll - ry * this.fSinHeadRoll;
    this.tmpY = this.fLiveHeadPivotY + rx * this.fSinHeadRoll + ry * this.fCosHeadRoll;
  }

  private faceProfileCache: { part: LoadedPart; span: number; profile: FaceProfile | null } | null =
    null;
  private jawCache: { part: LoadedPart; ys: Float32Array } | null = null;

  /** Canvas y of the face's lower edge at canvas x (rest pose), NaN past the face. */
  private artTopCache = new WeakMap<LoadedPart, Float32Array>();

  /** Canvas y of the first opaque pixel of a part's art in the column at canvas x. */
  private artTopAt(part: LoadedPart, x: number): number {
    if (!part.alpha) return NaN;
    const { w, h, data } = part.alpha;
    let tops = this.artTopCache.get(part);
    if (!tops) {
      tops = new Float32Array(w).fill(NaN);
      for (let i = 0; i < w; i++) {
        for (let j = 0; j < h; j++)
          if (data[j * w + i] > 127) {
            tops[i] = j;
            break;
          }
      }
      this.artTopCache.set(part, tops);
    }
    const b = part.meta.bounds;
    const i = Math.floor(((x - b.x) / b.w) * w);
    if (i < 0 || i >= w) return NaN;
    return b.y + (tops[i] / h) * b.h;
  }

  private jawYAt(x: number): number {
    let c = this.jawCache;
    const part = this.skull.faceBasePart as LoadedPart | null;
    if (!part?.alpha) return NaN;
    if (!c || c.part !== part) {
      const { w, h, data } = part.alpha;
      // Where each column's alpha falls through one half, to a fraction of a pixel, then
      // smoothed: whole-pixel steps would show as a sawtooth along the shadow's edge.
      let ys = new Float32Array(w).fill(NaN);
      for (let i = 0; i < w; i++) {
        for (let j = h - 1; j >= 0; j--) {
          const a0 = data[j * w + i];
          if (a0 > 127) {
            const a1 = j + 1 < h ? data[(j + 1) * w + i] : 0;
            ys[i] = j + 0.5 + (a0 - 127.5) / Math.max(1, a0 - a1);
            break;
          }
        }
      }
      for (let pass = 0; pass < 2; pass++) {
        const sm = new Float32Array(ys);
        for (let i = 1; i + 1 < w; i++) {
          if (ys[i - 1] === ys[i - 1] && ys[i + 1] === ys[i + 1]) {
            sm[i] = (ys[i - 1] + 2 * ys[i] + ys[i + 1]) / 4;
          }
        }
        ys = sm;
      }
      c = this.jawCache = { part, ys };
    }
    const b = part.meta.bounds,
      n = c.ys.length;
    const f = ((x - b.x) / b.w) * n - 0.5;
    const i0 = Math.floor(f);
    if (i0 < 0 || i0 + 1 >= n) return NaN;
    const t = f - i0;
    return b.y + ((c.ys[i0] * (1 - t) + c.ys[i0 + 1] * t) / part.alpha.h) * b.h;
  }

  private lidCache: {
    part: LoadedPart;
    top: Float32Array;
    bot: Float32Array;
    i0: number;
    i1: number;
  }[] = [];

  /**
   * The open (MOUTH_CAVITY) or rounded (MOUTH_POUT) mouth's own shape change for a rest point,
   * before the head transform, into tmpX/tmpY. u and v default to the point's place in b.
   */
  private mouthShapeInPlace(
    role: RigRole,
    b: PartRect,
    px: number,
    py: number,
    u = (px - b.x) / b.w,
    v = (py - b.y) / b.h
  ): void {
    const px1 = this.mouthProfile.pxScale;
    const cx = b.x + b.w * 0.5;
    if (role === Role.MOUTH_POUT) {
      const fine = this.fine;
      // Pressed or shrugged lips make the pout narrower; lifted and dropped lips make it taller.
      const sx = Math.max(
        0.42,
        0.72 + this.fMouthFunnel * 0.4 - this.fMouthPucker * 0.2 - fine.weigh(0.14, 0.08, 0, 0)
      );
      const sy =
        (0.52 +
          this.fMouthOpen * 0.68 +
          this.fMouthFunnel * 0.16 -
          this.fMouthPucker * 0.14 +
          fine.weigh(0, 0, 0.1, 0.12)) *
        fine.pressed(0.3);
      const cy = b.y + b.h * 0.5;
      this.tmpX = cx + (px - cx) * sx + this.fMouthShiftX * 0.85;
      this.tmpY = cy + (py - cy) * sy + fine.lipShiftY(v, 3.0 * px1, 1.6 * px1, 1.8 * px1);
      return;
    }
    const topY = b.y + b.h * this.mouthProfile.hingeV;
    const cornerLift = evalBezierPath1D(u, 1.0, 0.0, 0.0, 1.0) * (1 - v * 0.65);
    const rounded = computeRoundedVowelLocalScales(
      Math.max(0.42, this.fMouthScaleX),
      this.fMouthScaleY,
      this.fMouthForm,
      u,
      v,
      this.fSingleTopologyRoundness,
      this.roundedVowelScratch
    );
    const cornerLiftPx = computeSafeMouthCornerLiftPx(
      this.fMouthForm,
      b.h,
      rounded[1],
      rounded[2],
      px1
    );
    this.tmpX = cx + (px - cx) * rounded[0] + this.fMouthShiftX;
    const shaped =
      topY +
      (py - topY) * rounded[1] -
      this.fMouthForm * cornerLiftPx * cornerLift -
      this.fMouthX * (u - 0.5) * 4.8 * px1;
    this.tmpY = shaped + this.fine.cavityShiftY(u, v) * px1;
  }

  /**
   * Moves a mouth vertex near the outline so it keeps its rest distance to the outline after
   * mouthShapeInPlace stretches the mouth: the outline itself moves and bends as before, but
   * a line drawn along it keeps its width however wide or flat the mouth gets. Reads and
   * writes tmpX/tmpY (the vertex's plain shape change).
   */
  private keepMouthLineInPlace(
    ld: Float32Array,
    i: number,
    role: RigRole,
    b: PartRect,
    px: number,
    py: number
  ): void {
    const k = (i >> 1) * 3;
    const d = ld[k],
      nx = ld[k + 1],
      ny = ld[k + 2];
    const ad = Math.abs(d);
    const w = ad < 1.5 ? 1 : Math.max(0, (3 - ad) / 1.5);
    if (w <= 0) return;
    const mx = this.tmpX,
      my = this.tmpY;
    // The nearest outline point, where it goes, and how the shape change stretches there.
    const qx = px - d * nx,
      qy = py - d * ny,
      e = 0.5;
    this.mouthShapeInPlace(role, b, qx, qy);
    const ox = this.tmpX,
      oy = this.tmpY;
    this.mouthShapeInPlace(role, b, qx + e, qy);
    const a = (this.tmpX - ox) / e,
      c = (this.tmpY - oy) / e;
    this.mouthShapeInPlace(role, b, qx, qy + e);
    const bb = (this.tmpX - ox) / e,
      dd = (this.tmpY - oy) / e;
    // Normals go by the inverse transpose.
    let tx = dd * nx - c * ny,
      ty = -bb * nx + a * ny;
    const tl = Math.hypot(tx, ty) || 1;
    tx /= tl;
    ty /= tl;
    this.tmpX = mx + w * (ox + d * tx - mx);
    this.tmpY = my + w * (oy + d * ty - my);
  }

  /**
   * Near closure or rounded vowels the outline bands can overlap. Limit their common
   * correction before the head transform so the mouth never draws over itself.
   */
  private prepareMouthLine(
    part: LoadedPart,
    line: MouthLine,
    dst: Float32Array,
    restOffset: Float32Array | null = null
  ): number {
    const { basePositions: base, uvs, role, grid } = part;
    const b = part.meta.bounds;
    for (let i = 0; i < base.length; i += 2) {
      const bx0 = restOffset ? base[i] + restOffset[i] : base[i];
      const by0 = restOffset ? base[i + 1] + restOffset[i + 1] : base[i + 1];
      this.mouthShapeInPlace(role, b, bx0, by0, uvs[i], uvs[i + 1]);
      line.plain[i] = this.tmpX;
      line.plain[i + 1] = this.tmpY;
      this.keepMouthLineInPlace(line.distances, i, role, b, bx0, by0);
      dst[i] = this.tmpX;
      dst[i + 1] = this.tmpY;
    }
    // A compressed, sideways pucker can fold even before line correction.
    // Use a constant width across the rows as the safe end of that blend.
    if (
      role === Role.MOUTH_CAVITY &&
      this.fSingleTopologyRoundness > 0 &&
      hasGridFold(line.plain, grid.cols, grid.rows)
    ) {
      const cx = b.x + b.w * 0.5;
      const sx = Math.max(0.42, this.fMouthScaleX);
      for (let i = 0; i < base.length; i += 2) {
        const bx0 = restOffset ? base[i] + restOffset[i] : base[i];
        line.plain[i] = cx + (bx0 - cx) * sx + this.fMouthShiftX;
      }
    }
    return limitGridBlend(line.plain, dst, grid.cols, grid.rows);
  }

  /**
   * Canvas y of an eye white's top (or bottom) edge at canvas x (rest pose), smoothed over a
   * few pixels and held at its end values past the white's sides; NaN without the white's
   * alpha.
   */
  private lidYAt(left: boolean, x: number, bottom = false): number {
    const c = this.lidEdges(left);
    if (!c) return NaN;
    const ys = bottom ? c.bot : c.top;
    const b = c.part.meta.bounds,
      n = ys.length;
    const f = Math.max(c.i0, Math.min(c.i1, ((x - b.x) / b.w) * n - 0.5));
    const k = Math.min(c.i1 - 1, Math.floor(f));
    const t = Math.max(0, Math.min(1, f - k));
    const yy = k < c.i0 ? ys[c.i0] : ys[k] * (1 - t) + ys[k + 1] * t;
    return b.y + (yy / c.part.alpha!.h) * b.h;
  }

  /** How far canvas x lies past the sides of the eye white's drawn part (0 inside). */
  private lidOutside(left: boolean, x: number): number {
    const c = this.lidEdges(left);
    if (!c) return 0;
    const b = c.part.meta.bounds,
      n = c.top.length;
    const xa = b.x + ((c.i0 + 0.5) / n) * b.w,
      xb = b.x + ((c.i1 + 0.5) / n) * b.w;
    return Math.max(0, xa - x, x - xb);
  }

  /** How far canvas x lies from the middle of the eye white: 1 at its drawn sides. */
  private lidAcross(left: boolean, x: number): number {
    const c = this.lidEdges(left);
    if (!c) return 0;
    const b = c.part.meta.bounds,
      n = c.top.length;
    const mid = b.x + (((c.i0 + c.i1) / 2 + 0.5) / n) * b.w;
    return Math.abs(x - mid) / Math.max(1, (((c.i1 - c.i0) / 2) * b.w) / n);
  }

  /** How far the head has turned this eye to the far side: 0 not at all, 1 fully. */
  private lidAway(left: boolean): number {
    return Math.max(0, Math.min(1, -this.lidInnerSide(left) * this.fTurnX));
  }

  /** Which way the nose lies from this eye: 1 for larger canvas x, -1 for smaller. */
  private lidInnerSide(left: boolean): number {
    const a = (left ? this.lidL : this.lidR).scleraPart?.meta.bounds;
    const b = (left ? this.lidR : this.lidL).scleraPart?.meta.bounds;
    return a && b ? Math.sign(b.x + b.w / 2 - a.x - a.w / 2) : 0;
  }

  /**
   * Canvas y, at canvas x, of the line an eye shuts onto (rest pose). A head drawn tilted has
   * its eyes on a slanted line: a lid that shut level would lie askew on that face. An eye
   * opened wider than drawn (open > 1) grows straight up and down.
   */
  private shutLineY(left: boolean, x: number, open: number): number {
    const a = (left ? this.lidL : this.lidR).scleraPart!.meta.bounds;
    const cy = a.y + a.h * 0.58;
    const b = (left ? this.lidR : this.lidL).scleraPart?.meta.bounds;
    if (!this.fLashBend || !this.layout.projectLids || !b || open > 1) return cy;
    const slope = (b.y + b.h / 2 - a.y - a.h / 2) / (b.x + b.w / 2 - a.x - a.w / 2 || 1);
    const t = (x - a.x - a.w / 2) / (a.w / 2);
    // Shut, the lid lies along the lower lid: a shallow bow, deepest in the middle.
    // Turned away, the eye narrows, and the same bow would curl its short lid into a hook.
    const depth = LID_SHUT_BOW * a.w * Math.max(0, 1 - open) * (1 - 0.55 * this.lidAway(left));
    const lid = left ? this.lidL : this.lidR;
    const bow = depth * (lid.active ? lid.arc(t) : Math.max(-0.6, 1 - t * t));
    return cy + slope * (t * a.w) * 0.5 + bow;
  }

  private lidEdges(left: boolean) {
    const lid = left ? this.lidL : this.lidR;
    const part = lid.scleraPart as LoadedPart | null;
    if (!part?.alpha) return null;
    let c = lid.edgesCache as LidCacheEntry | null;
    if (c && c.part === part) return c;
    c = this.lidCache.find((e) => e.part === part) ?? null;
    if (!c) {
      const { w, h, data } = part.alpha;
      const top = new Float32Array(w).fill(NaN);
      const bot = new Float32Array(w).fill(NaN);
      let i0 = -1,
        i1 = -1;
      for (let i = 0; i < w; i++) {
        // Where the column's alpha crosses one half, to a fraction of a pixel.
        for (let j = 0; j < h; j++) {
          const a1 = data[j * w + i];
          if (a1 > 127) {
            const a0 = j > 0 ? data[(j - 1) * w + i] : 0;
            top[i] = j + 0.5 - (a1 - 127.5) / Math.max(1, a1 - a0);
            if (i0 < 0) i0 = i;
            i1 = i;
            break;
          }
        }
        for (let j = h - 1; j >= 0; j--) {
          const a0 = data[j * w + i];
          if (a0 > 127) {
            const a1 = j + 1 < h ? data[(j + 1) * w + i] : 0;
            bot[i] = j + 0.5 + (a0 - 127.5) / Math.max(1, a0 - a1);
            break;
          }
        }
      }
      if (i0 < 0) return null;
      // Box passes about 2.5 canvas px wide: the white's corners fall steeply, and a lash
      // that follows every column there buckles.
      const r = Math.max(1, Math.round((2.5 * w) / part.meta.bounds.w));
      const smooth = (ys: Float32Array) => {
        for (let i = i0 + 1; i <= i1; i++) if (ys[i] !== ys[i]) ys[i] = ys[i - 1];
        for (let pass = 0; pass < 2; pass++) {
          const sm = new Float32Array(ys);
          for (let i = i0; i <= i1; i++) {
            let sum = 0;
            for (let k = -r; k <= r; k++) sum += ys[Math.max(i0, Math.min(i1, i + k))];
            sm[i] = sum / (2 * r + 1);
          }
          ys.set(sm);
        }
      };
      smooth(top);
      smooth(bot);
      c = { part, top, bot, i0, i1 };
      this.lidCache = [...this.lidCache.filter((e) => this.parts.includes(e.part)), c];
    }
    lid.edgesCache = c;
    return c;
  }

  /** The default drop is already part of faceWarpDy; overlays and seam targets reconstruct it. */
  private jawDeltaY(x: number, y: number, defaultBounds?: PartRect): number {
    if (this.fJawMesh) {
      return this.fJawMeshDeltaPx === 0
        ? 0
        : evalJawMeshDeltaY(x, y, this.fJawCenterX, this.fJawMesh, this.fJawMeshDeltaPx);
    }
    return defaultBounds && this.fJawDropPx !== 0
      ? evalDefaultFaceExtraJawDeltaY(x, y, defaultBounds, this.fJawDropPx)
      : 0;
  }

  /** Where face_base draws its rest point (x, y) this frame (the FACE_BASE deform). */
  private faceRestToLiveInPlace(x: number, y: number): void {
    const face = this.skull.faceBasePart;
    const b = face ? face.meta.bounds : { x: 0, y: 0, w: 1, h: 1 };
    const u = (x - b.x) / b.w,
      v = (y - b.y) / b.h;
    evalCubicWarpDeltaInto(u, v, this.faceWarpDx, this.faceWarpDy, this.warpOut);
    const jawY = this.jawDeltaY(x, y);
    const chinLock = 1 - Math.pow(Math.max(0, (v - 0.58) / 0.42), 1.5) * 0.68;
    const role = this.skullRole;
    const depth = this.skull.simpleDepth;
    this.skullRole = setSkullRoleDepth(this.skull, Role.FACE_BASE);
    this.applyHeadTransformInPlace(
      x + this.warpOut[0],
      y + this.warpOut[1] + jawY,
      0.42 * chinLock,
      0.36 * chinLock,
      0.055
    );
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
  }

  /** Inner and outer ends of the upper lashes, for the eye on the canvas' left, then right. */
  private eyeEndsFor(): [[number, number], [number, number]][] | null {
    const rt = getRendererRuntime(this);
    syncPartRefs(rt, this.parts, this.partMap, this.skull, this.lidL, this.lidR);
    const r = rt.pEyeRLashesUpper?.meta.bounds,
      l = rt.pEyeLLashesUpper?.meta.bounds;
    if (!l || !r) return null;
    const trim = 0.04;
    return [
      [
        [r.x + r.w * (1 - trim), r.y + r.h * 0.6],
        [r.x + r.w * trim, r.y + r.h * 0.6],
      ],
      [
        [l.x + l.w * trim, l.y + l.h * 0.6],
        [l.x + l.w * (1 - trim), l.y + l.h * 0.6],
      ],
    ];
  }

  private faceProfileFor(manifest: RigManifest): FaceProfile | null {
    if (!this.skull.active) return null;
    const part = this.parts.find((p) => p.role === Role.FACE_BASE && p.alpha && !p.meta.roleAs);
    if (!part?.alpha) return null;
    const c = this.faceProfileCache;
    if (c && c.part === part && c.span === this.poseSpan) return c.profile;
    // Traced at rest pose: the frame depends only on the manifest eye line and span.
    this.skull.prepare(manifest, this.poseSpan, 0, 0);
    const profile = this.skull.buildProfile(part.alpha, part.meta.bounds);
    this.skull.prepare(manifest, this.poseSpan, this.fTurnX, this.fTurnY);
    this.faceProfileCache = { part, span: this.poseSpan, profile };
    return profile;
  }

  private fairRowsCache: { profile: FaceProfile; rows: FairRows | null } | null = null;

  private fairRowsFor(): FairRows | null {
    const profile = this.skull.profile,
      part = this.faceProfileCache?.part;
    if (!profile || !part?.alpha) return null;
    if (this.fairRowsCache?.profile !== profile)
      this.fairRowsCache = {
        profile,
        rows: this.skull.buildFairRows(part.alpha, part.meta.bounds),
      };
    return this.fairRowsCache!.rows;
  }

  /** Projects the painted nose tip the same way the nose part is deformed. */
  private setNoseUniforms(manifest: RigManifest): void {
    const gl = this.gl;
    if (this.noseRest?.manifest !== manifest) {
      const nose = manifest.parts.find((p) => p.id === 'nose');
      this.noseRest = nose
        ? { manifest, x: nose.bounds.x + nose.bounds.w / 2, y: nose.bounds.y + nose.bounds.h * 0.6 }
        : { manifest, x: NaN, y: NaN };
    }
    const rest = this.noseRest;
    if (!Number.isFinite(rest.x) || this.renderConfig.noseProfile === false) {
      gl.uniform3f(this.uNose, 0, 0, 0);
      return;
    }
    const role = this.skullRole;
    const depth = this.skull.simpleDepth;
    this.skullRole = setSkullRoleDepth(this.skull, Role.NOSE);
    this.applyHeadTransformInPlace(
      rest.x,
      rest.y + noseWrinkleLiftY(this.fSneer),
      0.88,
      0.78,
      0.04,
      true
    );
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
    // The nose tip goes where the whole figure goes when the body shifts, and grows with it.
    const grown = this.bodyShift.project(this.tmpX, this.tmpY, this.xy);
    const angle = this.skull.eyeAngle + Math.atan2(this.fSinHeadRoll, this.fCosHeadRoll);
    gl.uniform3f(this.uNose, this.xy[0], this.xy[1], this.poseSpan * grown);
    gl.uniform2f(this.uNoseAxis, Math.cos(angle), Math.sin(angle));
  }

  private readonly locks = new FrontHair();

  private prepareLocks(anchors: UnifiedRigAnchors, p: ParamValues): void {
    const locks = this.locks,
      span = this.poseSpan;
    locks.active =
      this.skull.active &&
      !!span &&
      anchors.hasBangsBounds &&
      this.skull.solid?.hairRoundness !== undefined &&
      !!this.renderConfig.frontHairUnified;
    if (!locks.active) return;
    this.prepareTuck();
    locks.prepare(span, p.ParamHairFront, p.ParamHairSide1, p.ParamHairSide2);
    this.readyEyeGuard();
    const g = this.eyeGuard;
    if (!g.ready) return;
    const role = this.skullRole;
    const depth = this.skull.simpleDepth;
    this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
    this.skull.round = true;
    const yaw = Math.min(1, Math.abs(this.fTurnX));
    const turn = yaw < 0.12 ? yaw * yaw * (2 / 0.12 - yaw / (0.12 * 0.12)) : yaw;
    for (let k = 0; k < 2; k++) {
      const sign = k === 0 ? 1 : -1;
      const overlap = span * 0.13;
      const x = g.restX[k] - sign * overlap,
        y = g.restY[k] + span * 0.085;
      locks.swing(x, y, anchors);
      this.applyHeadTransformInPlace(x + locks.dx, y + locks.dy, 0, 0, 0);
      const gap =
        ((this.tmpX - g.liveX[k]) * this.fCosHeadRoll +
          (this.tmpY - g.liveY[k]) * this.fSinHeadRoll) *
        sign;
      const want = -overlap * g.width[k] * (1 - 0.68 * turn) + EYE_CLEAR_TURN * span * turn;
      locks.setGuard(k, x, y, want - gap, turn);
    }
    this.skull.round = false;
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
  }

  private relaxHairInPlace(restY: number, restX?: number): void {
    if (!this.hangSpan) return;
    // Long lengths hang down; the portion attached to the skull stays rigid.
    const below = Math.max(0, restY - this.fNeckBase0Y);
    const hang = this.manifest?.hairHang ?? this.renderConfig.hairHang;
    if (hang === undefined) {
      const weight = Math.min(1, below / (2 * this.hangSpan));
      this.tmpX += below * this.fSinHeadRoll * weight * 0.58;
      this.tmpY += below * (1 - this.fCosHeadRoll) * weight * 0.58;
      return;
    }
    // Turn the hanging length back by the head's own tilt about the head pivot: shifting it
    // sideways alone leaves hair fanned out to the sides sweeping up and down like a board.
    // The body's own lean stays, so hair lying on the back goes with the torso. The bend is
    // spread over a long stretch, so a coarse hair mesh does not show it as a kink.
    const weight = Math.min(1, below / (4 * this.hangSpan));
    const w =
      hang *
      (restX !== undefined && this.skull.rear.active
        ? releaseTilt(restX - this.fHeadBase0X, restY - this.fHeadBase0Y, this.hangSpan)
        : weight * weight * (3 - 2 * weight));
    this.rotate2DInPlace(
      this.tmpX,
      this.tmpY,
      this.fLiveHeadPivotX,
      this.fLiveHeadPivotY,
      -this.fHeadOwnRoll * w
    );
  }

  /**
   * render.frontHairUnified: bangs and side locks as one head of hair. Every point moves by the
   * same function of its height (one sway, one depth), so where a side lock meets the bangs
   * both layers move together and nothing slides or doubles.
   */
  private frontHairInPlace(
    x: number,
    y: number,
    bx0: number,
    by0: number,
    anchors: UnifiedRigAnchors,
    p: ParamValues,
    /** strandGroup: canvas x of the piece's centre, whose turn the whole piece takes. */
    groupX = NaN,
    /** A clip or strap on the hair: its middle. */
    stiffAt?: readonly [number, number],
    partId?: string
  ): void {
    if (this.locks.active) {
      this.locks.swing(bx0, by0, anchors);
      this.placeOnCrown(x + this.locks.dx, y + this.locks.dy, bx0, by0, stiffAt, partId);
      const clearance = this.locks.clearance(bx0, by0);
      this.tmpX += clearance * this.fCosHeadRoll;
      this.tmpY += clearance * this.fSinHeadRoll;
      if (this.tuck.on) this.tuckHairInPlace();
      this.relaxHairInPlace(by0, bx0);
      return;
    }
    // The roots ride the head; the swing builds through the middle of the hair to its ends. The
    // fringe is short and keeps to its own small swing; toward the side locks it hands over to
    // theirs by where a point lies, so overlapping layers stay together. The outer hair of a
    // lock swings a little wider than the hair against the face.
    const onL = bx0 > anchors.bangsCx ? anchors.hasSideHairL : !anchors.hasSideHairR;
    const lockTop = onL ? anchors.sideHairLTopY : anchors.sideHairRTopY;
    const lockH = onL ? anchors.sideHairLH : anchors.sideHairRH;
    const t = Math.max(0, Math.min(1, (by0 - lockTop) / lockH));
    const tf = anchors.hasBangsBounds
      ? Math.max(0, Math.min(1, (by0 - anchors.bangsTopY) / anchors.bangsH))
      : t;
    const off = anchors.hasBangsBounds ? Math.abs(bx0 - anchors.bangsCx) / anchors.bangsHalfW : 1.2;
    const e0 = Math.max(0, Math.min(1, (off - 0.45) / 0.75));
    const beside = e0 * e0 * (3 - 2 * e0);
    const rise = Math.min(1, t / 0.7);
    const wide = 1 + 0.3 * Math.max(0, Math.min(1, off - 1));
    const lockX =
      (p.ParamHairSide1 * 11 * rise * rise * (3 - 2 * rise) + p.ParamHairSide2 * 22 * t * t) * wide;
    const fringeX = p.ParamHairFront * 9 * Math.pow(tf, 1.6);
    const swayX = fringeX + (lockX - fringeX) * beside;
    const liftY = -Math.abs(p.ParamHairSide2) * 5 * t * t * beside;
    const hx = x + swayX,
      hy = y + liftY;
    if (!this.skull.active || !anchors.hasBangsBounds) {
      const prevRole = this.skullRole;
      const prevDepth = this.skull.simpleDepth;
      if (!this.skull.active) this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
      this.applyHeadTransformInPlace(hx, hy, 0, 0, 0);
      this.skullRole = restoreSkullRoleDepth(this.skull, prevRole, prevDepth);
      this.relaxHairInPlace(by0, bx0);
      return;
    }
    const pin = this.renderConfig.hairRootPin;
    if (this.skull.solid) {
      this.placeOnCrown(hx, hy, bx0, by0, stiffAt, partId);
      if (this.poseSpan) this.clearEyesInPlace(bx0, by0, beside, 0, wide);
      this.relaxHairInPlace(by0, bx0);
      return;
    }
    // Straight strands on the arc-face turn. Above the fringe's tips each point moves by a
    // straight blend from the crown seat (roots pinned under the hat, rigging spec: the roots
    // on top of the head do not move) to the turn the column takes at the tips, so a straight
    // strand stays straight and only swings about its root; the tips carry the near side
    // spreading and the far side drawing in. Below the tips (the side locks' lengths) each
    // point follows the head surface where it lies, which meets the blend at the tips.
    const yRef = anchors.bangsTopY + 0.8 * anchors.bangsH;
    let k = 1;
    if (pin) k = Math.max(0, (by0 - pin.at[1]) / Math.max(1, yRef - pin.at[1]));
    const fringe = groupX === groupX;
    this.skull.round = !!pin?.arc;
    // A fringe strand runs on straight to its tip; the long side locks turn to the cheek.
    const hang = by0 >= yRef && !fringe;
    if (hang && !pin?.arc) {
      this.frontFieldInPlace(hx, hy, bx0, 0, anchors);
    } else {
      const yRead = hang ? hy : yRef;
      this.frontFieldInPlace(hx, yRead, bx0, 0, anchors);
      // The tilt of the head carries a point by how far it is from the pivot, so the offset read
      // at the tips' height is brought to the point's own height. Without that the blend below
      // bends every strand the wrong way round when the head tilts.
      const drop = yRead - hy;
      const refX = this.tmpX - hx + drop * this.fSinHeadRoll,
        refY = this.tmpY - yRead - drop * (this.fCosHeadRoll - 1);
      let rootX = refX,
        rootY = refY;
      if (pin) {
        this.crownSeatInPlace(hx, hy, pin);
        rootX = this.tmpX - hx;
        rootY = this.tmpY - hy;
      }
      if (pin?.arc) {
        // Hair lies on the round of the skull: its top edge travels with the hat that sits on it,
        // and from there each strand leaves toward the turn and comes down straight, like a
        // meridian. The curve starts at that edge, so no part of it in view is held still while
        // the rest bends, and it starts softly, so it has no corner.
        const top = pin.edge ? polylineY(pin.edge, bx0) : anchors.bangsTopY;
        const end = anchors.bangsTopY + ARC_END * anchors.bangsH;
        const t = Math.max(0, Math.min(1, (by0 - top) / Math.max(1, end - top)));
        const s = t < CROWN_EASE ? (t * t) / (2 * CROWN_EASE) : t - CROWN_EASE / 2;
        const q = s / (1 - CROWN_EASE / 2);
        const bow = pin.arc * q * (2 - q) + (1 - pin.arc) * t;
        const turn = Math.min(1, Math.abs(this.fAx) * 2);
        const down = hang ? 1 : k + Math.max(0, t - k) * turn;
        const a = this.skull.eyeAngle,
          cr = this.fCosHeadRoll,
          sr = this.fSinHeadRoll;
        const ex = Math.cos(a) * cr - Math.sin(a) * sr,
          ey = Math.cos(a) * sr + Math.sin(a) * cr;
        const dx = refX - rootX,
          dy = refY - rootY;
        const across = (dx * ex + dy * ey) * bow,
          along = (dy * ex - dx * ey) * down;
        this.tmpX = hx + rootX + ex * across - ey * along;
        this.tmpY = hy + rootY + ey * across + ex * along;
      } else {
        this.tmpX = hx + rootX + (refX - rootX) * k;
        this.tmpY = hy + rootY + (refY - rootY) * k;
      }
    }
    this.skull.round = false;
    if (groupX === groupX && this.poseSpan) {
      // Strand groups lie on the curve of the head: the middle piece stands furthest forward
      // and leads the turn, the pieces either side lie further back and lag by their distance
      // from the middle. So the near-side piece opens away from the middle and the far-side
      // piece closes in under it (rigging spec: near side spreads, far side gathers). Nothing
      // at the roots, the full lag at the tips.
      const lag = Math.min(1, Math.abs(groupX - anchors.bangsCx) / anchors.bangsHalfW);
      this.tmpX -= STRAND_GROUP_LAG * this.poseSpan * this.fAx * lag * Math.min(1, k);
    }
    if (this.poseSpan) this.clearEyesInPlace(bx0, by0, beside, fringe ? Math.min(1, k) : 0, wide);
    this.relaxHairInPlace(by0, bx0);
  }

  /**
   * The front hair's turn at a point: the front of a dome over the fringe, the side of the
   * head toward the side locks, chosen by where the point lies (not by its layer), so where a
   * side lock overlaps the fringe both move alike.
   */
  private frontFieldInPlace(
    x: number,
    y: number,
    bx0: number,
    _rootW: number,
    anchors: UnifiedRigAnchors
  ): void {
    const role = this.skullRole;
    const depth = this.skull.simpleDepth;
    this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
    this.applyHeadTransformInPlace(x, y, 0, 0, 0);
    const sx = this.tmpX,
      sy = this.tmpY;
    this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_BANGS);
    this.applyHeadTransformInPlace(x, y, 0, 0, 0);
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
    const e = Math.max(
      0,
      Math.min(1, (Math.abs(bx0 - anchors.bangsCx) / anchors.bangsHalfW - 0.45) / 0.75)
    );
    const side = e * e * (3 - 2 * e);
    this.tmpX += (sx - this.tmpX) * side;
    this.tmpY += (sy - this.tmpY) * side;
  }

  /** The live jaw corner the near front hair goes in with (faceTurn.place.jaw.hair). */
  private readonly tuck = { on: false, x: 0, y: 0, c: 1, s: 0, at: new Float32Array(2) };

  private prepareTuck(): void {
    const t = this.tuck;
    t.on = this.skull.active && this.skull.jawCorner(t.at);
    if (!t.on) return;
    const role = this.skullRole,
      depth = this.skull.simpleDepth,
      keepX = this.tmpX,
      keepY = this.tmpY;
    this.skullRole = setSkullRoleDepth(this.skull, Role.FACE_BASE);
    this.applyHeadTransformInPlace(t.at[0], t.at[1], 0, 0, 0);
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
    const a = this.skull.eyeAngle;
    t.c = Math.cos(a) * this.fCosHeadRoll - Math.sin(a) * this.fSinHeadRoll;
    t.s = Math.sin(a) * this.fCosHeadRoll + Math.cos(a) * this.fSinHeadRoll;
    // Where the corner stands before it is tucked in: the hair is placed by that.
    this.skull.jawTuck(0, 0, t.at);
    t.x = this.tmpX - (t.at[0] * t.c - t.at[1] * t.s);
    t.y = this.tmpY - (t.at[0] * t.s + t.at[1] * t.c);
    this.tmpX = keepX;
    this.tmpY = keepY;
  }

  /** One field over where the hair lies, so the layers of the front hair never slide apart. */
  private tuckHairInPlace(): void {
    const t = this.tuck,
      x = (this.tmpX - t.x) / this.poseSpan,
      y = (this.tmpY - t.y) / this.poseSpan;
    this.skull.jawTuck(x * t.c + y * t.s, y * t.c - x * t.s, t.at);
    this.tmpX += t.at[0] * t.c - t.at[1] * t.s;
    this.tmpY += t.at[0] * t.s + t.at[1] * t.c;
  }

  private placeOnCrown(
    hx: number,
    hy: number,
    bx0: number,
    by0: number,
    stiffAt?: readonly [number, number],
    partId?: string
  ): void {
    const pin = this.renderConfig.hairRootPin;
    // One solid: root and tip are carried by the same turn of the same head.
    const role = this.skullRole;
    const depth = this.skull.simpleDepth;
    this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
    this.skull.round = true;
    this.applyHeadTransformInPlace(hx, hy, 0, 0, 0);
    if (stiffAt) {
      // A clip or strap gives less than hair: half of it keeps to its own middle.
      const sx = this.tmpX,
        sy = this.tmpY;
      this.applyHeadTransformInPlace(stiffAt[0], stiffAt[1], 0, 0, 0);
      const ox = hx - stiffAt[0],
        oy = hy - stiffAt[1],
        c = this.fCosHeadRoll,
        s = this.fSinHeadRoll;
      this.tmpX = (sx + this.tmpX + ox * c - oy * s) / 2;
      this.tmpY = (sy + this.tmpY + ox * s + oy * c) / 2;
    }
    this.skull.round = false;
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
    const join = this.renderConfig.headSolid?.headwear?.join;
    if (join && pin && partId === join.part) {
      // Sewn to the hat and lying on the hair: it goes with the hat at the seam and keeps
      // half way between the two from there on.
      const far = Math.hypot(bx0 - join.at[0], by0 - join.at[1]) / join.reach;
      const w = 1 - 0.5 * smoothstep01(0.25, 1, far);
      const sx = this.tmpX,
        sy = this.tmpY;
      this.crownSeatInPlace(hx, hy, pin);
      this.tmpX = sx + (this.tmpX - sx) * w;
      this.tmpY = sy + (this.tmpY - sy) * w;
    }
  }

  /** render.hairRootPin: where a point riding rigidly with the crown seat goes (tmpX, tmpY). */
  private crownSeatInPlace(
    x: number,
    y: number,
    pin: NonNullable<CharacterRenderConfig['hairRootPin']>
  ): void {
    const role = this.skullRole;
    const depth = this.skull.simpleDepth;
    const worn = this.renderConfig.headSolid?.headwear;
    const at = pin.at;
    this.skull.anchorAt(at[0], at[1], 0, false);
    if (worn) this.skull.anchorDepth = worn.depth / this.poseSpan;
    this.skullRole = setSkullRoleDepth(this.skull, HEAD_ANCHOR_ROLE[pin.kind]);
    try {
      this.applyHeadTransformInPlace(x, y, 0, 0, 0);
    } finally {
      this.skull.clearAnchor();
      this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
    }
  }

  /**
   * Accumulate caster coverage once in the reusable clip mask
   * target. Drawing-space projection includes contributors just outside the
   * cropped view. The stencil prevents overlapping locks darkening twice.
   */
  private drawSoftCast(
    receivers: readonly LoadedPart[],
    casters: readonly LoadedPart[],
    alpha: number,
    soft: number,
    color: readonly [number, number, number],
    offset: (caster: LoadedPart, out: [number, number]) => boolean
  ): void {
    const gl = this.gl;
    const dx = this.cachedViewportW,
      dy = this.cachedViewportH;
    const proj = this.castTransform;
    const crown = receivers === this.layers.crown;
    const group = crown || receivers === this.layers.backHairUnder;
    const shadow = crown
      ? this.renderConfig.headSolid?.headwear?.shape?.contact
      : group
        ? this.renderConfig.backHairShadow
        : this.renderConfig.neckShadow;
    const radius = shadow?.soft ?? soft;
    castProjection(
      proj,
      this.cachedCanvasW,
      this.cachedCanvasH,
      dx,
      dy,
      this.cachedZoom,
      this.cachedPanX,
      this.cachedPanY,
      radius
    );
    this.beginMask(dx, dy);
    gl.uniform4fv(this.uCast, proj);
    const ramp = crown ? this.renderConfig.headSolid?.headwear?.shape?.contact?.ramp : undefined;
    gl.uniform2f(this.uCastRamp, ramp?.[0] ?? 0, ramp?.[1] ?? 0);
    const off: [number, number] = [0, 0];
    for (const caster of casters) {
      const a = liveAlpha(caster);
      if (a > 0.002 && offset(caster, off))
        this.drawPartMesh(caster, a, 0, 0, 0, 10, off[0], off[1]);
    }
    this.bindMask();
    gl.uniform2f(this.uCastStep, proj[0] * soft * 0.62, proj[1] * soft * 0.62);
    gl.uniform3f(this.uShadowCol, color[0], color[1], color[2]);
    if (group) {
      this.setStencilTest(true);
      gl.clear(gl.STENCIL_BUFFER_BIT);
      gl.stencilFunc(gl.EQUAL, 0, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
    }
    // Multiply the tint only where ink is already present. Even the black
    // band of a collar must darken and retain its coverage under the chin.
    this.setBlend(true, gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA);
    for (const part of receivers) {
      if (liveAlpha(part) > 0.002) this.drawPartMesh(part, alpha, 0, 0, 0, group ? 11 : 12);
    }
    this.setBlend(true, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (group) this.setStencilTest(false);
    this.endClip();
    gl.uniform3f(
      this.uShadowCol,
      FRINGE_SHADOW_COLOR[0],
      FRINGE_SHADOW_COLOR[1],
      FRINGE_SHADOW_COLOR[2]
    );
  }

  /**
   * Casts the live silhouettes of `casters` onto `receivers`, clipped to them, as a soft shadow:
   * a ring of taps `soft` px wide, each pixel darkened once however many casters and taps
   * cover it. `offset` gives each caster's offset (false: it casts nothing).
   */
  private drawCastShadow(
    receivers: readonly LoadedPart[],
    casters: readonly LoadedPart[],
    alpha: number,
    soft: number,
    color: readonly [number, number, number],
    offset: (caster: LoadedPart, out: [number, number]) => boolean
  ): void {
    const gl = this.gl;
    if (this.renderConfig.light?.softCast && soft > 0) {
      this.drawSoftCast(receivers, casters, alpha, soft, color, offset);
      return;
    }
    const off: [number, number] = [0, 0];
    this.setStencilTest(true);
    gl.uniform3f(this.uShadowCol, color[0], color[1], color[2]);
    const taps = soft > 0 ? BACK_SHADOW_TAPS : BACK_SHADOW_CENTER;
    // All taps use exactly the same receiver stencil. Clear to 0 outside
    // the silhouette and stamp 255 inside. A descending reference lets a
    // pixel pass only on the first caster hit for each successive tap.
    gl.clear(gl.STENCIL_BUFFER_BIT);
    this.setColorMask(false);
    gl.stencilFunc(gl.ALWAYS, 0xff, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    for (const receiver of receivers)
      if (receiver.meta.visible) this.drawPartMesh(receiver, 1, 0, 0, 0, 2);
    this.setColorMask(true);
    for (let ti = 0; ti < taps.length; ti += 3) {
      const tx = taps[ti] * soft;
      const ty = taps[ti + 1] * soft;
      const ta = alpha * taps[ti + 2];
      gl.stencilFunc(gl.LESS, 0xfe - ti / 3, 0xff);
      for (const caster of casters) {
        const a = caster.meta.visible ? caster.liveOpacity : 0;
        if (a <= 0.002 || !offset(caster, off)) continue;
        this.drawPartMesh(caster, ta * a, 0, 0, 0, 3, off[0] + tx, off[1] + ty);
      }
    }
    gl.uniform3f(
      this.uShadowCol,
      FRINGE_SHADOW_COLOR[0],
      FRINGE_SHADOW_COLOR[1],
      FRINGE_SHADOW_COLOR[2]
    );
    this.setStencilTest(false);
  }

  /**
   * Keeps front hair off the eyes. At rest the art decides how the hair frames them; when the
   * head turns the eyes travel further than the hair beside them, and a swinging lock adds to
   * it. So a lock level with an eye is eased outward by whatever it has gained on the eye's
   * outer corner, plus a little more on a turn, and fringe tips are lifted by whatever they
   * have dropped toward the lashes. Above and below the eye the push fades out along the strand.
   */
  private clearEyesInPlace(
    bx0: number,
    by0: number,
    beside: number,
    tips: number,
    wide: number
  ): void {
    const g = this.eyeGuard;
    if (!g.ready) this.readyEyeGuard();
    if (!g.ready) return;
    const side = bx0 > g.midX ? 0 : 1,
      out = side ? -1 : 1;
    const hx = this.tmpX,
      hy = this.tmpY,
      c = this.fCosHeadRoll,
      s = this.fSinHeadRoll;
    const relX = (hx - g.liveX[side]) * c + (hy - g.liveY[side]) * s;
    let px = 0,
      py = 0;
    if (beside > 0) {
      // The eye turning away narrows, so the same overlap would hide more of it: the overlap the
      // art has at rest shrinks with the eye, and opens further the more the head is turned.
      const turn = Math.min(1, Math.abs(this.fAx) * 1.3);
      const a = out * (bx0 - g.restX[side]);
      const want =
        (a < 0 ? a * g.width[side] * (1 - 0.75 * turn) : a * (1 - 0.45 * turn)) +
        EYE_CLEAR_TURN * this.poseSpan * turn;
      const gained = want - out * relX;
      const d = Math.abs(by0 - g.restY[side]) / this.poseSpan;
      const near = Math.max(0, Math.min(1, (1.15 - d) / 0.8));
      if (gained > 0)
        px = out * gained * near * near * (3 - 2 * near) * beside * (1 - (wide - 1) * 1.6);
    }
    if (tips > 0) {
      // How far the tip has come down on the lashes, passing smoothly from one eye to the other.
      const drop = (k: number) =>
        -(hx - g.liveX[k]) * s + (hy - g.liveY[k]) * c - (by0 - g.restY[k]);
      const m = Math.max(0, Math.min(1, (bx0 - g.restX[1]) / (g.restX[0] - g.restX[1])));
      const left = drop(1),
        dropped = left + (drop(0) - left) * m * m * (3 - 2 * m);
      if (dropped > 0) py = -dropped * tips * tips * (1 - beside);
      // Turned and bowed, the fringe slides over the eye on the far side: its tips rise off it.
      const far = smoothstep01(-0.45, 0.05, ((bx0 - g.midX) * Math.sign(this.fAx)) / this.poseSpan);
      const bow = Math.max(0, -this.fAy) * Math.abs(this.fAx);
      const low = by0 - g.restY[this.fAx > 0 ? 0 : 1] + 0.2 * this.poseSpan;
      if (low > 0) py -= FAR_EYE_LIFT * low * bow * far;
    }
    this.tmpX = hx + px * c - py * s;
    this.tmpY = hy + px * s + py * c;
  }

  /** Where the outer corners of the two eyes are this frame (0: the eye on the right of the canvas). */
  private readonly eyeGuard = {
    ready: false,
    midX: 0,
    restX: [0, 0],
    restY: [0, 0],
    liveX: [0, 0],
    liveY: [0, 0],
    width: [1, 1],
  };

  private readyEyeGuard(): void {
    const rt = getRendererRuntime(this);
    syncPartRefs(rt, this.parts, this.partMap, this.skull, this.lidL, this.lidR);
    const g = this.eyeGuard,
      l = rt.pEyeLLashesUpper?.meta.bounds,
      r = rt.pEyeRLashesUpper?.meta.bounds;
    if (!l || !r) return;
    const keepX = this.tmpX,
      keepY = this.tmpY,
      role = this.skullRole,
      depth = this.skull.simpleDepth;
    g.midX = (l.x + l.w + r.x) / 2;
    this.skullRole = setSkullRoleDepth(this.skull, Role.EYE_LASHES_UPPER);
    this.skull.eyesFree = true;
    for (const [k, x, y, inner] of [
      [0, l.x + l.w, l.y + l.h * 0.6, l.x],
      [1, r.x, r.y + r.h * 0.6, r.x + r.w],
    ] as const) {
      this.applyHeadTransformInPlace(inner, y, 0.72, 0.68, 0.05, true);
      const ix = this.tmpX,
        iy = this.tmpY;
      this.applyHeadTransformInPlace(x, y, 0.72, 0.68, 0.05, true);
      g.width[k] = Math.min(
        1,
        Math.hypot(this.tmpX - ix, this.tmpY - iy) / Math.max(1, Math.abs(x - inner))
      );
      g.restX[k] = x;
      g.restY[k] = y;
      g.liveX[k] = this.tmpX;
      g.liveY[k] = this.tmpY;
    }
    this.skull.eyesFree = false;
    this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
    this.tmpX = keepX;
    this.tmpY = keepY;
    g.ready = true;
  }

  /** Follow the crown at the root. Hand over to the hanging lengths from jaw to shoulder. */
  private blendHairRim(x: number, y: number, ry: number, behind: boolean): void {
    if (ry < this.fNeckBase0Y + (BACK_HAND_OVER - 0.6) * this.poseSpan) {
      const t = smoothstep01(-0.6, BACK_HAND_OVER - 0.6, (ry - this.fNeckBase0Y) / this.poseSpan);
      const bx = this.tmpX,
        by = this.tmpY;
      const role = this.skullRole;
      const depth = this.skull.simpleDepth;
      this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
      this.skull.outline = true;
      this.skull.behind = behind;
      this.applyHeadTransformInPlace(x, y, 0, 0, 0);
      this.skull.outline = false;
      this.skull.behind = false;
      this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
      this.tmpX += (bx - this.tmpX) * t;
      this.tmpY += (by - this.tmpY) * t;
    }
  }

  /** Shared projection for the simulated centre lines and their painted meshes. */
  private drapeRear(x: number, y: number, rx: number, ry: number): void {
    this.applyHeadTransformInPlace(x, y, 0, 0, 0);
    this.blendHairRim(x, y, ry, false);
    this.relaxHairInPlace(ry, rx);
  }
  private readonly projectLength = (
    x: number,
    y: number,
    rx: number,
    ry: number,
    out: Float32Array | [number, number]
  ): void => {
    this.drapeRear(x, y, rx, ry);
    out[0] = this.tmpX;
    out[1] = this.tmpY;
  };

  /** Sideways swing of the inner back hair at a rest height: none at the nape, most at its ends. */
  private innerBackSway(restY: number, p: ParamValues): number {
    if (!this.poseSpan) return 0;
    const t = Math.max(0, Math.min(1, (restY - this.fNeckBase0Y) / (2.5 * this.poseSpan)));
    return p.ParamHairBack1 * 6 * t * t * (3 - 2 * t) + p.ParamHairBack2 * 9 * t * t;
  }

  /** render.backHairGlobe weights for the back hair's vertices, traced once from its alpha. */
  private globeWeights(part: LoadedPart): Float32Array | null {
    const globe = this.renderConfig.backHairGlobe;
    if (!globe || !part.alpha) return null;
    if (part.globeW) return part.globeW;
    // Distance in from the outermost hair on each row, so the gaps between hanging strands
    // do not count as outline: every strand inside the mass turns as one sheet.
    const { w: aw, h: ah, data } = part.alpha;
    const b = part.meta.bounds;
    const left = new Float32Array(ah).fill(NaN),
      right = new Float32Array(ah).fill(NaN);
    for (let j = 0; j < ah; j++) {
      for (let i = 0; i < aw; i++)
        if (data[j * aw + i] > 127) {
          left[j] = i;
          break;
        }
      for (let i = aw - 1; i >= 0; i--)
        if (data[j * aw + i] > 127) {
          right[j] = i;
          break;
        }
    }
    // Smooth the edges down the rows: a strand tip ending must not step the weights.
    const span = Math.max(1, Math.round((ah * 24) / b.h));
    const edge = (arr: Float32Array, j: number): number => {
      let s = 0,
        n = 0;
      for (let k = Math.max(0, j - span); k <= Math.min(ah - 1, j + span); k++)
        if (arr[k] === arr[k]) {
          s += arr[k];
          n++;
        }
      return n ? s / n : NaN;
    };
    const verts = part.basePositions;
    const out = new Float32Array(verts.length / 2);
    for (let k = 0; k < out.length; k++) {
      const j = Math.max(0, Math.min(ah - 1, Math.round(((verts[k * 2 + 1] - b.y) / b.h) * ah)));
      const l = edge(left, j),
        r = edge(right, j);
      if (l !== l || r !== r) {
        out[k] = 0;
        continue;
      }
      const xi = ((verts[k * 2] - b.x) / b.w) * aw;
      const d = (Math.min(xi - l, r - xi) * b.w) / aw;
      const t = Math.max(0, Math.min(1, d / globe.rim));
      out[k] = t * t * (3 - 2 * t);
    }
    part.globeW = out;
    return out;
  }

  // Retained for API snapshot stability; delegates directly to applyHeadTransformInPlace.
  // oxlint-disable-next-line no-unused-private-class-members
  private applyHairTransformInPlace(
    x: number,
    y: number,
    _rootWeight: number,
    _depthX: number,
    _depthY: number,
    _perspective: number
  ): void {
    this.applyHeadTransformInPlace(x, y, 0, 0, 0);
  }

  private applyNeckDeformInPlace(xIn: number, yIn: number): void {
    const neckT = Math.max(0, Math.min(1.4, (this.fNeckCollarY - yIn) / this.fNeckSpan));
    if (neckT <= 0.0001) {
      this.evalBodyPointInPlace(xIn, yIn, 1.0, true);
      return;
    }
    const clampedT = neckT < 1 ? neckT : 1;
    const smoothW = clampedT * clampedT * (3 - 2 * clampedT);
    const overTab = neckT > 1 ? neckT - 1 : 0;

    let lx = xIn - this.fNeckBase0X;
    let ly = yIn - this.fNeckBase0Y;
    lx *= 1 - overTab * (0.14 + Math.abs(this.fAx) * 0.16);
    if (!this.skull.active && overTab > 0 && lx * this.fTurnX > 0) {
      // Tuck the hidden far-cheek backing tab inward to stay behind face_base's turned contour.
      const overTuck = Math.min(1, overTab / 0.4);
      projectSimpleHeadPointPrecomputed(
        this.fHeadBase0X + lx,
        this.fHeadBase0Y,
        this.fHeadBase0X,
        this.fHeadBase0Y,
        this.skull.simpleSpan,
        this.skull.simpleCosYaw,
        this.skull.simpleSinYaw,
        0,
        0,
        this.xy
      );
      const tuckedLx = this.xy[0] - this.fHeadBase0X;
      lx += (tuckedLx - lx) * overTuck;
    }
    const flareUp = this.manifest?.faceTurn?.shape?.neckFlareUp ?? 0;
    if (flareUp && this.fAy > 0) {
      // Looking up, the underside of the jaw shows: the top of the neck widens toward
      // the jaw instead of meeting it as a narrow column.
      const top = neckT < 1 ? neckT : 1;
      lx *= 1 + flareUp * this.fAy * top * top;
    }
    ly *= 1 + this.fAy * 0.14 * clampedT;
    lx += this.fNeckFollowX * smoothW;

    let localBend: number;
    if (!this.skull.active && !this.fCollarPinned) {
      // Single C¹ ramp across the full neck height with a curvature-bounded cap so compact necks never fold.
      const u = Math.min(1, neckT / 1.4);
      const ramp = u * u * (3 - 2 * u);
      const cap = Math.min(Math.abs(this.fHeadOwnRoll), 0.18 * (this.fNeckSpan / 24));
      localBend = (this.fHeadOwnRoll < 0 ? -cap : cap) * ramp;
    } else {
      localBend = this.fNeckRoll * smoothW + this.fAzRad * 0.36 * overTab;
    }
    this.rotate2DInPlace(lx, ly, 0, 0, localBend);
    const bxLocal = this.tmpX;
    const byLocal = this.tmpY;

    this.rotate2DInPlace(
      bxLocal,
      byLocal,
      0,
      0,
      this.fLiveBodyRollAtNeck * (1 - this.fNeckUpright * smoothW)
    );
    this.tmpX += this.fLiveNeckBaseX;
    this.tmpY += this.fLiveNeckBaseY + this.fNeckPitchY * smoothW;
    if (this.skull.active && !this.neckJoin) {
      // Carry the hidden upper neck beneath the jaw, pinning the collar.
      const overlap = Math.max(0, Math.min(1, (this.fNeckCollarY - yIn) / (this.poseSpan * 0.72)));
      const bend =
        Math.abs(this.fAx) * 0.1 + Math.max(0, this.fAy) * 0.24 + Math.abs(this.fAzRad) * 0.09;
      this.tmpX += overlap * this.fAx * this.poseSpan * 0.115;
      this.tmpY -= overlap * bend * this.poseSpan;
    }
    if (this.fCollarPinned && smoothW < 1) {
      // Toward the collar the neck hands over to the body, so the collar's top edge moves
      // with the chest and only the skin between it and the jaw stretches.
      const nx = this.tmpX,
        ny = this.tmpY;
      this.evalBodyPointInPlace(xIn, yIn, 1.0, true);
      this.tmpX += (nx - this.tmpX) * smoothW;
      this.tmpY += (ny - this.tmpY) * smoothW;
    }
  }

  private readonly canClipPout = (id: string): boolean => {
    const mask = this.partMap.get(id);
    if (!mask?.meta.visible) return false;
    if (!isMouthRole(mask.role)) return mask.liveOpacity > CLIP_MASK_MIN_OPACITY;
    // A pout cannot replace the opening that provides its own stencil.
    if (mask.role !== Role.MOUTH_GENERIC) return false;
    const { opacity, angleOpacity } = mask.meta;
    const fade = angleOpacity
      ? angleFade(
          angleOpacity,
          this.fTurnOn ? this.fAngleXDeg : 0,
          this.fTurnOn ? this.fAngleYDeg : 0
        )
      : 1;
    return (
      opacity * fade * Math.max(0.15, this.fOpenAlpha) * this.fine.cavityAlpha >
      CLIP_MASK_MIN_OPACITY
    );
  };

  private preparePout(_p: ParamValues): void {
    const coverage = mouthPoutCoverage(
      this.layers.pout,
      this.fAngleXDeg,
      this.fAngleYDeg,
      this.fTurnOn,
      this.canClipPout
    );
    const poutDriver = Math.max(this.fMouthPucker, this.fMouthFunnel);
    const pout = computePoutBlend(poutDriver, this.tongue.poutKeep, coverage > 0);
    // Angle opacity is applied to the drawing in deformPart. Use it here only
    // to determine how much of the ordinary opening the drawing replaces.
    this.fPoutAlpha = this.fOpenAlpha * pout;
    this.fPoutBlend = pout * coverage;
    this.fCavityShown = mouthCavityDrawn(
      this.layers.cavity,
      ownAlpha,
      this.fOpenAlpha,
      this.fPoutBlend
    );
    this.tongue.plan(
      this.layers.cavity,
      this.layers.tongue,
      this.layers.tongueOut,
      ownAlpha,
      liveAlpha
    );
    this.fMouthFallbackWeight = 1 - coverage;
    this.fSingleTopologyRoundness = computeRoundedVowelAmount(
      this.fMouthFunnel,
      this.fMouthPucker,
      this.fMouthFallbackWeight
    );
    const fineScale = this.fine.weigh(-0.14, -0.1, 0.08, 0.06);
    const rawScaleX =
      0.86 +
      this.fMouthForm * 0.28 -
      this.fMouthFunnel * 0.32 -
      this.fMouthPucker * 0.38 +
      fineScale;
    const baseScaleX = this.layout.authoredMouth
      ? rawScaleX
      : Math.max(0.25 + 0.19 * this.fMouthFallbackWeight, Math.min(1.45, rawScaleX));
    this.fMouthScaleX = computeRoundedMouthScaleX(
      baseScaleX,
      this.fMouthForm,
      this.fMouthFunnel,
      this.fMouthPucker,
      this.fine.weigh(-0.12, -0.06, 0.05, 0.04),
      this.fMouthFallbackWeight
    );
    this.fMouthScaleY = computeRoundedMouthScaleY(
      this.fine.heightScale,
      this.fMouthFunnel,
      this.fMouthPucker,
      this.fMouthFallbackWeight
    );
    this.fMouthShiftX = this.fMouthX * 7.5 * this.mouthProfile.pxScale;
  }

  /**
   * Computes all frame-constant FK pivots, expression scalars, and shared 4x4 Bezier warp grids
   * ONCE per frame instead of 117x per frame — zero closures, zero allocations.
   */
  private prepareFrameKinematics(
    p: ParamValues,
    manifest: RigManifest,
    anchors: UnifiedRigAnchors,
    timeSec: number,
    turnOn: boolean
  ): void {
    const W = manifest.canvasWidth;
    const H = manifest.canvasHeight;

    this.fTurnOn = turnOn;
    this.fTimeSec = timeSec;
    const hr = manifest.headRange;
    this.fAx = hr ? (p.ParamAngleX / 30) * hr.x : p.ParamAngleX / 30;
    this.fAy = hr ? (p.ParamAngleY / 30) * hr.y : p.ParamAngleY / 30;
    // A rig whose deformers turn the head says how much of the built-in parallax to keep on top
    // of them (usually none).
    const parallax =
      turnOn && manifest.head9Axis && this.head9AxisDeformers.length > 0
        ? manifest.head9Axis.parallaxScale
        : 1;
    this.fTurnX = this.fAx * parallax;
    this.fTurnY = this.fAy * parallax;

    for (let di = 0; di < this.head9AxisDeformers.length; di++) {
      const def = this.head9AxisDeformers[di];
      def.active = turnOn && evalKeyformsInto(def.keyforms, p, def.liveDx, def.liveDy);
      if (def.rotation) {
        if (turnOn) evalKeyformsRotationInto(def.keyforms, p, def.rot);
        else {
          def.rot[0] = 0;
          def.rot[1] = 1;
        }
      }
      if (turnOn) {
        // Blend layers: weighted differences on top of the main keyforms.
        for (let bi = 0; bi < def.blends.length; bi++) {
          const b = def.blends[bi];
          if (evalKeyformsInto(b, p, def.blendDx, def.blendDy)) {
            for (let k = 0; k < def.liveDx.length; k++) {
              def.liveDx[k] += def.blendDx[k];
              def.liveDy[k] += def.blendDy[k];
            }
            def.active = true;
          }
          if (def.rotation) {
            evalKeyformsRotationInto(b, p, def.blendRot);
            def.rot[0] += def.blendRot[0];
            def.rot[1] += def.blendRot[1] - 1;
          }
        }
      }
      if (def.rotation && (def.rot[0] !== 0 || def.rot[1] !== 1)) def.active = true;
      // Nesting: parents come first, so each deformer reads its parent's final shape.
      let srcDx: ArrayLike<number> = def.liveDx;
      let srcDy: ArrayLike<number> = def.liveDy;
      if (def.sampleDx && def.sampleDy) {
        for (let k = 0; k < 16; k++) {
          evalCubicWarpDeltaInto(
            (k % 4) / 3,
            Math.floor(k / 4) / 3,
            def.liveDx,
            def.liveDy,
            this.warpOut
          );
          def.sampleDx[k] = this.warpOut[0];
          def.sampleDy[k] = this.warpOut[1];
        }
        srcDx = def.sampleDx;
        srcDy = def.sampleDy;
      }
      updateHead9AxisDeformerState(
        this.head9AxisStates,
        di,
        srcDx,
        srcDy,
        def.rot[0],
        def.rot[1],
        this.h9MapOut
      );
    }
    const hrZ = manifest.headRange ? manifest.headRange.z : 1;
    this.fAzRad = (p.ParamAngleZ * hrZ * Math.PI) / 180;
    this.fBx = p.ParamBodyAngleX / 15;
    this.fBy = p.ParamBodyAngleY / 10;
    this.fBzRad = (p.ParamBodyAngleZ * Math.PI) / 180;
    this.fBreath = p.ParamBreath;

    this.fBodyPivotX = W * 0.5;
    this.fBodyPivotY = H * 0.88;
    this.fNeckBase0X = anchors.neckBase0X;
    this.fNeckBase0Y = anchors.neckBase0Y;
    const collarTop = this.renderConfig.collarTop;
    this.fCollarPinned = collarTop !== undefined;
    this.fLashBend = this.renderConfig.lashBend === true;
    this.fMouthLine = this.renderConfig.mouthLine === true;
    this.fChestTopY = anchors.neckBase0Y + 8;
    this.fNeckCollarY = collarTop !== undefined ? collarTop * H : this.fChestTopY;
    this.fHeadBase0X = anchors.headBase0X;
    this.fHeadBase0Y = anchors.headBase0Y;
    this.fNeckSpan = Math.max(24, this.fNeckCollarY - this.fHeadBase0Y);
    this.fUpperSpan = Math.max(1, this.fBodyPivotY - this.fHeadBase0Y);
    this.bodyShift.set(
      p.ParamBodyPosX,
      p.ParamBodyPosY,
      p.ParamBodyPosZ,
      W,
      H,
      this.fBodyPivotX,
      this.fBodyPivotY,
      this.fNeckBase0Y,
      this.fUpperSpan
    );

    const eyeSpan = Math.max(
      40,
      Math.min(
        120,
        Math.hypot(
          manifest.eyeLCenter[0] - manifest.eyeRCenter[0],
          manifest.eyeLCenter[1] - manifest.eyeRCenter[1]
        )
      )
    );
    this.poseSpan = manifest.faceTurn ? eyeSpan : 0;
    const rt = getRendererRuntime(this);
    syncPartRefs(rt, this.parts, this.partMap, this.skull, this.lidL, this.lidR);
    this.bodyShift.squeezeX = Math.abs(this.fBx) * 0.05;
    this.bodyShift.rollFactor = this.fBzRad * 0.52 * (this.poseSpan ? BODY_ROLL_SWING : 1);
    this.bodyShift.liftCoeff = this.poseSpan
      ? BODY_BACK_RISE * Math.max(0, this.fBy) -
        BODY_BOW_SINK * Math.max(0, -this.fBy) -
        (BODY_ROLL_SINK * Math.abs(this.fBzRad) * 180) / Math.PI
      : 0;
    const simpleYawRad = SIMPLE_HEAD_TURN_RAD * clampSimpleHeadAngle(this.fTurnX);
    this.skull.simpleSpan = resolveSimpleHeadSpan(manifest);
    this.skull.simpleCosYaw = Math.cos(simpleYawRad);
    this.skull.simpleSinYaw = Math.sin(simpleYawRad);
    this.skull.simplePitch = clampSimpleHeadAngle(this.fTurnY);
    this.skull.simpleDepth = simpleHeadLayerDepth(this.skullRole);
    const hangCfg = manifest.hairHang ?? this.renderConfig.hairHang;
    // Long hair hangs on any rig that asks for it, face-turn config or not.
    this.hangSpan = this.poseSpan || (hangCfg !== undefined ? eyeSpan : 0);
    // Leave room for tracking sources that already drive the body channels.
    this.neckJoin = manifest.faceTurn?.neckJoin;
    this.skull.prepare(manifest, this.poseSpan, this.fTurnX, this.fTurnY);
    this.skull.profile = this.faceProfileFor(manifest);
    const hs = this.renderConfig.headSolid;
    if (hs && this.poseSpan) {
      this.skull.solid = this.skull.solidFrom(hs);
      const depth = this.renderConfig.backHairGlobe?.drapeDepth;
      this.skull.rear.prepare(
        depth ? depth / this.poseSpan : 0,
        this.fTurnX,
        this.fTurnY,
        this.skull.solid.turn
      );
    } else if (!this.skull.analytic || !this.poseSpan) {
      this.skull.solid = null;
      this.skull.rear.prepare(0, this.fTurnX, this.fTurnY, 0);
    }
    this.skull.crownUp = this.renderConfig.hairRootPin?.arc ? CROWN_UP_TURN : 0;
    this.skull.eyeEnds = this.eyeEndsFor();
    this.shoulderLift =
      this.poseSpan *
      0.06 *
      this.fAy *
      (1 - 0.65 * Math.min(1, Math.abs(this.fBy))) *
      (this.renderConfig.shoulderLift ?? 1);
    // The face slides toward the turn on its own; the shoulders stay where they are.
    const clampedTurnX = Math.max(-1, Math.min(1, this.fTurnX));
    this.skull.pivotU = this.poseSpan ? 0.075 * clampedTurnX : 0;
    this.shoulderSlope = this.fAzRad * 0.135 * (1 - Math.min(1, Math.abs(this.fBzRad) * 4));

    // 1. Live Neck Base & Body Roll
    this.evalBodyPointInPlace(this.fNeckBase0X, this.fNeckBase0Y, 1.0, true, true);
    this.fLiveNeckBaseX = this.tmpX;
    this.fLiveNeckBaseY = this.tmpY;
    const neckBaseUWRaw = (this.fBodyPivotY - this.fNeckBase0Y) / this.fUpperSpan;
    const neckBaseUW = neckBaseUWRaw < 0 ? 0 : neckBaseUWRaw > 1.05 ? 1.05 : neckBaseUWRaw;
    const neckRollW = 0.32 + 0.68 * neckBaseUW;
    this.fLiveBodyRollAtNeck =
      this.fBzRad * 0.52 * (neckRollW < 1 ? neckRollW : 1) * (this.poseSpan ? BODY_ROLL_SWING : 1);
    // A leaning body carries the head along but does not tip it: the neck bends back
    // so the head stays upright, and only the head's own tilt rolls it.
    this.fNeckUpright = this.poseSpan ? 1 : 0;
    const bodyRollAtHead = this.fLiveBodyRollAtNeck * (1 - this.fNeckUpright);
    this.fBodyRollAtHead = bodyRollAtHead;

    // 2. Live Head Joint at top of neck (0.00px disconnect!)
    this.fNeckRoll = this.fAzRad * 0.32;
    this.fNeckFollowX = this.skull.active
      ? Math.max(-1, Math.min(1, this.fAx)) * this.poseSpan * 0.035
      : this.fAx * 6.5;
    const neckUp = manifest.faceTurn?.shape?.neckUp ?? 0;
    const neckLenScale =
      1 + this.fAy * (this.skull.active ? 0.08 : 0.14) + neckUp * Math.max(0, this.fAy);
    const neckVecX = this.fHeadBase0X - this.fNeckBase0X + this.fNeckFollowX;
    const neckVecY = (this.fHeadBase0Y - this.fNeckBase0Y) * neckLenScale;
    // Looking up lifts the shoulders and lengthens the neck; both raise the head's pivot.
    this.skull.setNeckShift(
      this.fNeckFollowX,
      (this.fHeadBase0Y - this.fNeckBase0Y) * (neckLenScale - 1) - this.shoulderLift
    );
    this.rotate2DInPlace(
      this.fLiveNeckBaseX + neckVecX,
      this.fLiveNeckBaseY + neckVecY,
      this.fLiveNeckBaseX,
      this.fLiveNeckBaseY,
      bodyRollAtHead + this.fNeckRoll
    );
    this.fNeckPitchY = this.poseSpan * BODY_PITCH_NECK * this.fBy;
    this.fLiveHeadPivotX = this.tmpX;
    this.fLiveHeadPivotY = this.tmpY + this.fNeckPitchY;
    const totalHeadRoll = bodyRollAtHead + this.fAzRad * (this.poseSpan ? 0.65 : 0.78);
    this.fCosHeadRoll = Math.cos(totalHeadRoll);
    this.fSinHeadRoll = Math.sin(totalHeadRoll);
    this.fHeadOwnRoll = totalHeadRoll - bodyRollAtHead;

    // 3. Shared expression scalars
    this.fOpenL = Math.max(0, Math.min(1.25, p.ParamEyeLOpen));
    this.fOpenR = Math.max(0, Math.min(1.25, p.ParamEyeROpen));
    this.fSmileL = Math.max(0, Math.min(1, p.ParamEyeLSmile));
    this.fSmileR = Math.max(0, Math.min(1, p.ParamEyeRSmile));
    // Each eye looks where both look, plus (left) or minus (right) the difference between them.
    this.look[0] = eyeGaze(p.ParamEyeBallX, p.ParamEyeBallDiffX, true);
    this.look[1] = eyeGaze(p.ParamEyeBallY, p.ParamEyeBallDiffY, true);
    this.look[2] = eyeGaze(p.ParamEyeBallX, p.ParamEyeBallDiffX, false);
    this.look[3] = eyeGaze(p.ParamEyeBallY, p.ParamEyeBallDiffY, false);
    this.fStarry = Math.max(0, Math.min(1, p.ParamEyeStarry));
    // A tongue on its way out parts the lips unless a dedicated mouth_tongue_out layer supports closed blep.
    const hasVisibleTongueOut = this.layers.tongueOut.some((part) => isDrawn(ownAlpha(part)));
    this.tongue.set(p.ParamMouthTongueOut, hasVisibleTongueOut);
    const mp = this.mouthProfile;
    this.fMouthOpen = Math.max(unit01(p.ParamMouthOpenY), this.tongue.mouthOpenFloor) * mp.openGain;
    this.fMouthForm = Math.max(-1, Math.min(1, p.ParamMouthForm)) * mp.formGain;
    this.fMouthFunnel = Math.max(0, Math.min(1, p.ParamMouthFunnel)) * mp.roundGain;
    this.fMouthPucker = Math.max(0, Math.min(1, p.ParamMouthPucker)) * mp.roundGain;
    this.fMouthX = Math.max(-1, Math.min(1, p.ParamMouthX)) * mp.shiftGain;
    this.fine.set(
      this.fMouthOpen,
      this.fMouthFunnel,
      this.fMouthPucker,
      unit01(p.ParamMouthPress) * mp.pressGain,
      unit01(p.ParamMouthShrug) * mp.pressGain,
      unit01(p.ParamMouthUpperUp) * mp.openGain,
      unit01(p.ParamMouthLowerDown) * mp.openGain
    );
    this.fSneer = unit01(p.ParamNoseSneer);
    this.fCheekPuff = Math.max(0, Math.min(1, p.ParamCheekPuff));

    const bend = this.fLashBend && this.renderConfig.smileBend === true;
    this.lidL.prepare(
      bend && !!this.lidEdges(true),
      this.fOpenL,
      this.fSmileL,
      this.lidAway(true),
      this.skull.eyeAngle
    );
    this.lidR.prepare(
      bend && !!this.lidEdges(false),
      this.fOpenR,
      this.fSmileR,
      this.lidAway(false),
      this.skull.eyeAngle
    );
    this.fSmileClosedL =
      !this.lidL.active && this.fSmileL > 0.76 && this.fOpenL < 0.45
        ? (this.fSmileL - 0.76) / 0.24
        : 0;
    this.fSmileClosedR =
      !this.lidR.active && this.fSmileR > 0.76 && this.fOpenR < 0.45
        ? (this.fSmileR - 0.76) / 0.24
        : 0;
    this.fClosedFactorL = Math.max(
      this.fOpenL < 0.32 ? (0.32 - this.fOpenL) / 0.32 : 0,
      this.fSmileClosedL
    );
    this.fClosedFactorR = Math.max(
      this.fOpenR < 0.32 ? (0.32 - this.fOpenR) / 0.32 : 0,
      this.fSmileClosedR
    );

    const scaleAngleDeg = hr && this.head9AxisDeformers.length === 0;
    this.fAngleXDeg = scaleAngleDeg ? p.ParamAngleX * hr.x : p.ParamAngleX;
    this.fAngleYDeg = scaleAngleDeg ? p.ParamAngleY * hr.y : p.ParamAngleY;
    const openT = computeMouthOpenAlpha(this.fMouthOpen);
    this.fOpenAlpha = openT;
    this.fClosedMouthAlpha = 1 - openT;
    const seam = this.renderConfig.lipSeam;
    if (seam) {
      this.lips.prepare(
        seam,
        this.fMouthOpen,
        this.fMouthForm,
        this.fMouthPucker,
        this.fMouthFunnel,
        this.fMouthX,
        this.fine
      );
      this.fOpenAlpha = this.lips.openAlpha;
      this.fClosedMouthAlpha = this.lips.closedAlpha;
    }
    if (!this.deferredMouthParts) this.preparePout(p);
    this.fTailTravelActive = Math.abs(p.ParamTailSway) > 0.002;
    this.fPendantSwing = evalPendantSwingAngle(dynamicPendantDriver(manifest, p), 1);

    // Bust field (amplitudes in px, scaled by the rig's own amount)
    const bust = manifest.bust;
    const bustX = p.ParamBustX || 0;
    const bustY = p.ParamBustY || 0;
    if (bust && bust.amount > 0 && Math.abs(bustX) + Math.abs(bustY) > 1e-4) {
      // Capped so the displacement gradient stays < 1 (no triangle fold-over).
      const amt = Math.min(1.5, bust.amount);
      this.fBustActive = true;
      this.fBustLX = bust.left[0];
      this.fBustLY = bust.left[1];
      this.fBustRX = bust.right[0];
      this.fBustRY = bust.right[1];
      this.fBustRx = bust.radius[0];
      this.fBustRy = bust.radius[1];
      this.fBustInvRx = 1 / bust.radius[0];
      this.fBustInvRy = 1 / bust.radius[1];
      this.fBustDX = bustX * bust.radius[0] * 0.2 * amt;
      this.fBustDY = bustY * bust.radius[1] * 0.26 * amt;
      this.fBustSquash = bustY * 0.09 * amt;
    } else {
      this.fBustActive = false;
    }

    // 4. Shared 4x4 Bezier Warp Grids (computed once per deformed frame)
    this.faceWarpDx.fill(0);
    this.faceWarpDy.fill(0);
    const puffX = this.fCheekPuff * 12.0;
    const jawDrive = computeJawDrive(
      this.fMouthOpen,
      this.fMouthFunnel,
      this.fine.lowerDown,
      this.fine.shrug
    );
    this.fJawMesh = manifest.jawMesh ?? null;
    this.fJawCenterX = manifest.mouthCenter[0];
    if (this.fJawMesh) {
      this.fJawMeshDeltaPx = computeEffectiveJawMeshDropPx(
        this.fJawMesh,
        jawDrive,
        Math.hypot(this.fAx, this.fAy)
      );
      this.fJawDropPx = 0;
    } else {
      this.fJawMeshDeltaPx = 0;
      this.fJawDropPx = jawDrive * DEFAULT_JAW_DROP_PX * mp.fallbackJawGain;
    }
    // A wrinkled nose or a lifted upper lip draws the middle of the face up a little.
    const midFaceLift = 0 - this.fSneer * 2.0 - this.fine.weigh(0, 0, 1.1, 0);
    const turnCheek = 0;
    this.faceWarpDx[8] = -puffX + turnCheek * 0.65;
    this.faceWarpDx[9] = -puffX * 0.3 + turnCheek;
    this.faceWarpDx[10] = puffX * 0.3 + turnCheek;
    this.faceWarpDx[11] = puffX + turnCheek * 0.65;
    this.faceWarpDy[8] = this.fCheekPuff * 2.5;
    this.faceWarpDy[9] = this.faceWarpDy[10] = midFaceLift;
    this.faceWarpDy[11] = this.fCheekPuff * 2.5;
    this.faceWarpDx[12] = -puffX * 0.4 + turnCheek * 0.22;
    this.faceWarpDx[13] = turnCheek * 0.18;
    this.faceWarpDx[14] = turnCheek * 0.18;
    this.faceWarpDx[15] = puffX * 0.4 + turnCheek * 0.22;
    this.faceWarpDy[13] = this.fJawDropPx;
    this.faceWarpDy[14] = this.fJawDropPx;

    this.backHairWarpDx.fill(0);
    this.backHairWarpDy.fill(0);
    const s1 = p.ParamHairBack1 * 19;
    const s2 = p.ParamHairBack2 * 36;
    const breathSpread = this.fBreath * 5.2;
    for (let c = 0; c < 4; c++) {
      const side = (c - 1.5) / 1.5;
      this.backHairWarpDx[4 + c] = s1 * 0.5;
      this.backHairWarpDx[8 + c] = s1 * 0.95 + side * breathSpread * 0.5;
      this.backHairWarpDx[12 + c] = s2 + side * breathSpread;
      this.backHairWarpDy[8 + c] = -Math.abs(s1) * 0.14;
      this.backHairWarpDy[12 + c] = -Math.abs(s2) * 0.19;
    }

    const prevRole = this.skullRole;
    const prevDepth = this.skull.simpleDepth;
    this.skullRole = setSkullRoleDepth(this.skull, Role.BACK_HAIR_WARP);
    const outBack1 = p.ParamHairBackOut1 ?? 0;
    const outBack2 = p.ParamHairBackOut2 ?? 0;
    for (const strand of this.layers.strands) {
      strand.updateScalars(
        p.ParamHairBack1,
        p.ParamHairBack2,
        outBack1,
        outBack2,
        this.innerBackSway(strand.spec.path[0][1], p),
        this.xy
      );
      if (this.skull.rear.active) strand.constrain(this.projectLength, this.poseSpan, this.xy);
    }
    this.skullRole = restoreSkullRoleDepth(this.skull, prevRole, prevDepth);
    this.eyeGuard.ready = false;
    this.prepareLocks(anchors, p);
    const reach = manifest.faceTurn?.fairOutline;
    this.skull.prepareFair(reach ? this.fairRowsFor() : null, reach ?? 0);
    const worn = hs?.headwear,
      shape = worn?.shape,
      seat = this.renderConfig.hairRootPin;
    if (worn && shape && seat && this.skull.solid) {
      this.crownSeatInPlace(shape.brim[0], shape.brim[1], seat);
      const cx = this.tmpX,
        cy = this.tmpY;
      const [px, py] = shape.pin;
      this.placeOnCrown(px, py, px, py);
      const pinX = this.tmpX,
        pinY = this.tmpY;
      const [tx, ty] = shape.band.end;
      this.placeOnCrown(tx, ty, tx, ty);
      const nod = (this.fTurnY > 0 ? this.skull.solid.up : this.skull.solid.down) * this.fTurnY;
      this.headwear.prepare(worn, {
        cx,
        cy,
        pinX,
        pinY,
        bandX: this.tmpX,
        bandY: this.tmpY,
        eye: this.skull.eyeAngle,
        roll: totalHeadRoll,
        yaw: this.fTurnX,
        pitch: this.fTurnY,
        turn: this.skull.solid.turn * this.fTurnX,
        nod,
        mid: p.ParamHeadRibbon1 ?? 0,
        tail: p.ParamHeadRibbon2 ?? 0,
        charm: p.ParamHeadPendant ?? 0,
      });
    } else this.headwear.clear();

    const fittings = this.renderConfig.bodice;
    if (fittings && this.poseSpan) {
      const span = this.poseSpan;
      const angle = this.fLiveBodyRollAtNeck + 0.74 * this.shoulderSlope;
      const scale = 1 - 0.034 * this.fBx * this.fBx;
      this.bodice.prepare(fittings, span, this.fAx, this.fAy, this.fAzRad, this.fNeckPitchY);
      this.evalBodyPointInPlace(...fittings.choker, 1, true);
      this.bodice.choker.set(
        fittings.choker,
        this.tmpX + span * (0.016 * this.fAx + 0.021 * this.fBx),
        this.tmpY,
        scale,
        1,
        angle + 0.051 * this.fAzRad
      );
      this.evalBodyPointInPlace(...fittings.buckle, 1, true);
      this.bodice.buckle.set(
        fittings.buckle,
        this.tmpX - 0.008 * span * this.fBx,
        this.tmpY,
        scale,
        1,
        angle
      );
      this.evalBodyPointInPlace(...fittings.wrist, 1, true);
      this.bodice.wrist.place(
        fittings.wrist,
        this.tmpX,
        this.tmpY,
        span * 0.69,
        span * 0.55,
        scale,
        angle,
        2.1
      );
      this.evalBodyPointInPlace(...fittings.plush.at, 1, true);
      this.bodice.plush.place(
        fittings.plush.at,
        this.tmpX,
        this.tmpY,
        span * 0.99,
        span * 1.54,
        1 - 0.016 * this.fBx * this.fBx,
        angle,
        1.78
      );
    }
    this.skirtSurface.prepare(
      this.renderConfig.skirtDrape,
      p.ParamSkirtSway,
      p.ParamRibbonSway,
      this.fBreath
    );
    this.skirtWarpDx.fill(0);
    this.skirtWarpDy.fill(0);
    const skirtS1 = p.ParamSkirtSway;
    const skirtS2 =
      this.hasSkirtSway2 && Number.isFinite(p.ParamSkirtSway2) ? p.ParamSkirtSway2 : skirtS1;
    this.fSkirtSway2 = skirtS2;
    const sLag = this.fSkirtSway2 - skirtS1;
    const m2 = Math.sqrt(skirtS2 * skirtS2 + 0.0225) - 0.15;
    const flareSway = 12 * skirtS2 * skirtS2 + 6 * m2;
    const flare = flareSway + this.fBreath * 4.0;
    for (let c = 0; c < 4; c++) {
      const side = (c - 1.5) / 1.5;
      const lee = 1 + 0.22 * Math.max(0, side * skirtS2);
      const pleat = (c % 2 === 0 ? 1 : -1) * 2.4 * sLag * (c === 1 || c === 2 ? 1 : 0.35);
      const dx2Sway = 16.5 * skirtS1 + 4.5 * skirtS2 + side * flareSway * 0.65 + pleat;
      const dx3Sway = 12 * skirtS1 + 24 * skirtS2 + side * flareSway * lee + 1.5 * pleat;
      this.skirtWarpDx[4 + c] = 7.2 * skirtS1 + side * flare * 0.25;
      this.skirtWarpDx[8 + c] = 16.5 * skirtS1 + 4.5 * skirtS2 + side * flare * 0.65 + pleat;
      this.skirtWarpDx[12 + c] = 12 * skirtS1 + 24 * skirtS2 + side * flare * lee + 1.5 * pleat;
      this.skirtWarpDy[4 + c] = -0.8 * skirtS1 * skirtS1;
      this.skirtWarpDy[8 + c] = -2.2 * skirtS1 * skirtS1 - side * skirtS1 * 3.5;
      this.skirtWarpDy[12 + c] = -5.8 * skirtS2 * skirtS2 - side * skirtS2 * 6.0;
      this.skirtSwayRowDiff[c] = dx3Sway - dx2Sway;
    }
  }

  private readonly gripTarget = new Float32Array(2);
  private readonly gripSelf = new Float32Array(2);
  private readonly gripTarget2 = new Float32Array(2);
  private readonly gripFrame = new Float64Array(4);

  /**
   * Rig-declared grip bindings (`grip: { part, at }`): after every part has been deformed this
   * frame, pull each gripping part so its `at` point lands exactly where the same rest-pose point
   * of the target part now is (e.g. a hand holding up a skirt follows the skirt sway).
   */
  private applyGlue(params: ParamValues): void {
    const rt = getRendererRuntime(this);
    const entries = rt.glueEntries;
    const pool = rt.gluePool;
    entries.length = 0;
    const pRec = params as unknown as Record<string, number>;
    for (let i = 0; i < this.glues.length; i++) {
      const g = this.glues[i];
      if (!g.a.meta.visible || !g.b.meta.visible || !g.pairs.length) continue;
      const strength = glueStrengthAt(g.spec.strength, pRec);
      if (!(strength > 0)) continue;
      let entry = pool[entries.length];
      if (!entry) {
        entry = {
          a: { rest: g.a.basePositions, live: g.a.deformedPositions },
          b: { rest: g.b.basePositions, live: g.b.deformedPositions },
          pairs: g.pairs,
          weight: g.spec.weight,
          strength,
        };
        pool.push(entry);
      } else {
        entry.a.rest = g.a.basePositions;
        entry.a.live = g.a.deformedPositions;
        entry.b.rest = g.b.basePositions;
        entry.b.live = g.b.deformedPositions;
        entry.pairs = g.pairs;
        entry.weight = g.spec.weight;
        entry.strength = strength;
      }
      entries.push(entry);
      g.a.bufferDirty = g.b.bufferDirty = true;
    }
    if (entries.length) applyGlues(entries);
  }

  /** Vertex pairs of a glue as found at rest ([iA, iB, ...]), or null if it is not loaded. */
  public getGluePairs(glueId: string): readonly number[] | null {
    return this.glues.find((g) => g.spec.id === glueId)?.pairs ?? null;
  }

  private hasVisibleGripTarget(grip: Readonly<PartGrip>): boolean {
    const t1 = this.partMap.get(grip.part);
    if (t1 && t1.meta.visible) return true;
    if (grip.at2 && grip.part2 && grip.part2 !== grip.part) {
      const t2 = this.partMap.get(grip.part2);
      if (t2 && t2.meta.visible) return true;
    }
    return false;
  }

  private applyOnePointRigidSE2Grip(
    part: LoadedPart,
    target: LoadedPart,
    gx: number,
    gy: number
  ): void {
    sampleGridRigidFrameInto(target.grid, gx, gy, this.gripFrame, this.gripTarget, this.gripSelf);
    const scale =
      this.bodyShift.active && this.bodyShift.lean !== 0
        ? this.bodyShift.project(gx, gy, this.xy)
        : 1;
    applyRigidSE2GripFromRestInPlace(
      part.deformedPositions,
      part.basePositions,
      gx,
      gy,
      this.gripFrame[0],
      this.gripFrame[1],
      this.gripFrame[2],
      this.gripFrame[3],
      scale
    );
  }

  private applyGripBindings(): void {
    for (let i = 0; i < this.gripParts.length; i++) {
      const part = this.gripParts[i];
      const grip = part.meta.grip;
      if (!grip || !part.meta.visible) continue;
      const target = this.partMap.get(grip.part);
      const target1Visible = Boolean(target && target.meta.visible);
      const [gx, gy] = grip.at;
      const mode = resolveEffectiveGripMode(grip, part.role === Role.PENDANT);
      if (grip.at2) {
        const target2 = grip.part2 ? this.partMap.get(grip.part2) : target;
        const target2Visible = Boolean(target2 && target2.meta.visible);
        if (!target1Visible && !target2Visible) continue;
        if (target1Visible && !target2Visible) {
          // 1-hand visibility fallback: stay locked rigidly to the remaining visible target.
          this.applyOnePointRigidSE2Grip(part, target!, gx, gy);
        } else if (!target1Visible && target2Visible) {
          this.applyOnePointRigidSE2Grip(part, target2!, grip.at2[0], grip.at2[1]);
        } else {
          sampleGridInto(target!.grid, gx, gy, this.gripTarget);
          sampleGridInto(target2!.grid, grip.at2[0], grip.at2[1], this.gripTarget2);
          if (
            part.role === Role.PROP_HAND &&
            grip.part2 !== undefined &&
            grip.part2 !== grip.part
          ) {
            const m0x = (gx + grip.at2[0]) * 0.5;
            const m0y = (gy + grip.at2[1]) * 0.5;
            const scale =
              this.bodyShift.active && this.bodyShift.lean !== 0
                ? this.bodyShift.project(m0x, m0y, this.xy)
                : 1;
            applyTwoPointRigidSE2GripFromRestInPlace(
              part.deformedPositions,
              part.basePositions,
              gx,
              gy,
              grip.at2[0],
              grip.at2[1],
              this.gripTarget[0],
              this.gripTarget[1],
              this.gripTarget2[0],
              this.gripTarget2[1],
              scale
            );
          } else {
            applySimilarityGripFromRestInPlace(
              part.deformedPositions,
              part.basePositions,
              gx,
              gy,
              grip.at2[0],
              grip.at2[1],
              this.gripTarget[0],
              this.gripTarget[1],
              this.gripTarget2[0],
              this.gripTarget2[1]
            );
          }
        }
      } else {
        if (!target1Visible) continue;
        if (mode === 'pendulum') {
          sampleGridInto(target!.grid, gx, gy, this.gripTarget);
          deformPendantRestInPlace(
            part.basePositions,
            part.deformedPositions,
            gx,
            gy,
            this.fPendantSwing
          );
          const scale =
            this.bodyShift.active && this.bodyShift.lean !== 0
              ? this.bodyShift.project(gx, gy, this.xy)
              : 1;
          if (scale !== 1) {
            const def = part.deformedPositions;
            const tx = this.gripTarget[0];
            const ty = this.gripTarget[1];
            for (let j = 0; j < def.length; j += 2) {
              def[j] = tx + (def[j] - gx) * scale;
              def[j + 1] = ty + (def[j + 1] - gy) * scale;
            }
          } else {
            applyRigidGripOffsetInPlace(
              part.deformedPositions,
              this.gripTarget[0] - gx,
              this.gripTarget[1] - gy
            );
          }
        } else if (mode === 'rigid') {
          if (part.role === Role.PENDANT) {
            sampleGridInto(target!.grid, gx, gy, this.gripTarget);
            sampleGridInto(part.grid, gx, gy, this.gripSelf);
            applyRigidGripOffsetInPlace(
              part.deformedPositions,
              this.gripTarget[0] - this.gripSelf[0],
              this.gripTarget[1] - this.gripSelf[1]
            );
          } else {
            this.applyOnePointRigidSE2Grip(part, target!, gx, gy);
          }
        } else {
          sampleGridInto(target!.grid, gx, gy, this.gripTarget);
          sampleGridInto(part.grid, gx, gy, this.gripSelf);
          applyGripOffsetInPlace(
            part.deformedPositions,
            part.basePositions,
            part.rootX,
            part.rootY,
            gx,
            gy,
            this.gripTarget[0] - this.gripSelf[0],
            this.gripTarget[1] - this.gripSelf[1]
          );
        }
      }
      part.bufferDirty = true;
    }
  }

  /**
   * Guards jaw-coupled layers against inverted triangles without doubling `deformPart` cost on
   * idle frames or merely foreshortened `faceTurn` silhouettes.
   */
  private guardJaw(part: LoadedPart, p: ParamValues, anchors: UnifiedRigAnchors): void {
    const ref = part.jawReference;
    const jawDelta = this.fJawMesh ? this.fJawMeshDeltaPx : this.fJawDropPx;
    if (!ref || Math.abs(jawDelta) <= 1e-4) return;
    let minX: number;
    let maxX: number;
    let minY: number;
    let maxY: number;
    if (this.fJawMesh) {
      const jm = this.fJawMesh;
      const halfW = jm.width * 0.5;
      const bottomY = resolveJawMeshBottomY(jm);
      const span = Math.max(1, bottomY - jm.pivotY);
      minX = this.fJawCenterX - halfW;
      maxX = this.fJawCenterX + halfW;
      minY = jm.pivotY;
      maxY =
        part.role === Role.NECK_SHADOW && this.fCollarPinned
          ? Math.max(bottomY + span * 1.6, part.meta.bounds.y + part.meta.bounds.h)
          : bottomY + span * 1.6;
    } else {
      const fb = this.skull.faceBasePart?.meta.bounds;
      if (!fb) return;
      const holdPx = fb.h * 0.12;
      const fadeLenPx = Math.max(fb.h * 0.45, Math.abs(this.fJawDropPx) * 2.0);
      minX = fb.x;
      maxX = fb.x + fb.w;
      minY = fb.y;
      maxY =
        part.role === Role.NECK_SHADOW && this.fCollarPinned
          ? Math.max(fb.y + fb.h + holdPx + fadeLenPx, part.meta.bounds.y + part.meta.bounds.h)
          : fb.y + fb.h + holdPx + fadeLenPx;
    }
    const { positions, cols, rows } = part.grid;
    if (!hasGridFoldInRegion(positions, part.basePositions, cols, rows, minX, maxX, minY, maxY)) {
      return;
    }
    const drop = this.fJawDropPx;
    const meshDrop = this.fJawMeshDeltaPx;
    this.fJawMeshDeltaPx = 0;
    this.fJawDropPx = 0;
    this.faceWarpDy[13] = 0;
    this.faceWarpDy[14] = 0;
    try {
      this.deformPart(part, p, anchors, ref);
    } finally {
      this.fJawMeshDeltaPx = meshDrop;
      this.fJawDropPx = drop;
      this.faceWarpDy[13] = drop;
      this.faceWarpDy[14] = drop;
    }
    restoreGridWinding(ref, positions, cols, rows);
  }

  private deformPart(
    part: LoadedPart,
    p: ParamValues,
    anchors: UnifiedRigAnchors,
    dst = part.deformedPositions
  ): void {
    const role = part.role;
    const lip = this.renderConfig.lipSeam;
    const seam =
      lip && (part.meta.id === lip.line || part.meta.id === lip.cavity || part.meta.id === lip.lip)
        ? lip
        : null;
    const base = part.basePositions;
    // Blend shapes on the part's own vertices move its rest positions before any deformer.
    let restOffset: Float32Array | null = null;
    if (part.vertexBlends) {
      const off = part.vertexOffset!;
      let any = false;
      for (const vb of part.vertexBlends) {
        const [k0, k1, t] = blendSegment(
          vb.keys,
          (p as unknown as Record<string, number>)[vb.param]
        );
        if (k0 === 0 && k1 === 0) continue;
        if (!any) {
          off.fill(0);
          any = true;
        }
        const f0 = vb.forms[k0],
          f1 = vb.forms[k1],
          s0 = 1 - t;
        for (let i = 0; i < off.length; i++) off[i] += s0 * f0[i] + t * f1[i];
      }
      if (any) restOffset = off;
    }
    const uvs = part.uvs;
    const b = part.meta.bounds;

    const rt = getRendererRuntime(this);
    syncPartRefs(rt, this.parts, this.partMap, this.skull, this.lidL, this.lidR);
    this.skullRole = setSkullRoleDepth(this.skull, role);
    const fittings = this.poseSpan ? this.renderConfig.bodice : undefined;
    const fittedPanel =
      fittings &&
      (role === Role.BODY_INNER || role === Role.ARM_LIMB || part.meta.id === fittings.lapel);
    const carriesPlush = part.meta.id === fittings?.plush.part;
    const projection =
      this.headwear.layer(part.meta.id) ?? this.skirtSurface.layer(part.meta.id) ?? role;
    const headAnchor = this.skull.active && projection === role ? part.meta.headAnchor : undefined;
    const ax = this.skull.active ? 0 : this.fAx;
    const axFlat = this.skull.active ? 0 : this.fTurnX;
    const ay = this.fAy;
    const bx = this.fBx;
    const bzRad = this.fBzRad;
    const breath = this.fBreath;
    const openL = this.fOpenL;
    const openR = this.fOpenR;
    const smileL = this.fSmileL;
    const smileR = this.fSmileR;
    const starry = this.fStarry;
    const mouthOpen = this.fMouthOpen;
    const mouthForm = this.fMouthForm;
    const mouthPucker = this.fMouthPucker;
    const mouthX = this.fMouthX;
    const fine = this.fine;
    const sneer = this.fSneer;
    // Used as angles, the sway values turn a hanging part's tip toward screen right when they
    // are positive; y runs down the canvas, so that is a negative rotation.
    const ribbonTurn = -p.ParamRibbonSway;
    const skirtTurn = -p.ParamSkirtSway;
    const cheekPuff = this.fCheekPuff;
    const timeSec = this.fTimeSec;
    const hasArmDrape = Boolean(part.meta.drape || part.drapeWeights);
    let drapeOffset = 0;
    if (role === Role.ARM_LIMB && hasArmDrape) {
      const idle = sleeveFlutter(timeSec, part.hashPhase);
      const input = p.ParamRibbonSway * 0.8 + p.ParamSkirtSway * 0.35 + idle;
      const amp = part.meta.drape ? (part.meta.drape.amp ?? 30) : 26;
      drapeOffset = drapeDrive(input) * amp;
    }

    let opacity = part.meta.opacity;
    let ledGlow = 0;
    let cheekBlush = 0;
    let sparkleBoost = 0;

    const isLeftPart = part.sideSign >= 0;
    const lookX = this.look[isLeftPart ? 0 : 2];
    const lookY = this.look[isLeftPart ? 1 : 3];
    const ownPupil = isLeftPart ? this.hasIndependentPupilsL : this.hasIndependentPupilsR;
    const lid = isLeftPart ? this.lidL : this.lidR;
    // With continuous smiles the upper lash is the closed eye throughout the blink.
    const lashBends = this.fLashBend && this.lidEdges(isLeftPart) !== null;
    const eyeClosedF = lashBends
      ? isLeftPart
        ? this.fSmileClosedL
        : this.fSmileClosedR
      : isLeftPart
        ? this.fClosedFactorL
        : this.fClosedFactorR;

    if (role === Role.EYE_CLOSED) {
      opacity = closedEyeAlpha(part.meta.opacity, eyeClosedF);
    } else if (
      role === Role.EYE_SCLERA ||
      role === Role.EYE_IRIS ||
      role === Role.EYE_PUPIL ||
      role === Role.EYE_HIGHLIGHT_MAIN ||
      role === Role.EYE_HIGHLIGHT_SUB ||
      role === Role.EYE_LASHES_UPPER ||
      role === Role.EYE_LASHES_LOWER ||
      role === Role.EYE_GENERIC
    ) {
      const eyeOpenVal = isLeftPart ? openL : openR;
      // A bent upper lash is the shut eye; the lower lash still fades as the lids meet.
      const bentUpper = lashBends && role === Role.EYE_LASHES_UPPER;
      const closedF =
        lashBends && role === Role.EYE_LASHES_LOWER
          ? isLeftPart
            ? this.fClosedFactorL
            : this.fClosedFactorR
          : eyeClosedF;
      const closeFade = bentUpper
        ? 1
        : lid.active
          ? lid.visibility
          : eyeOpenVal < 0.16
            ? Math.max(0, (eyeOpenVal - 0.04) / 0.12)
            : 1;
      opacity *= Math.max(0, 1 - closedF * 1.15) * closeFade;
    } else if (role === Role.EYE_STARRY) {
      const eyeOpenVal = isLeftPart ? openL : openR;
      opacity = starAlpha(part.meta.opacity, starry, eyeClosedF, eyeOpenVal);
    } else if (role === Role.EYE_CREASE) {
      opacity *= Math.max(0.28, 1 - eyeClosedF * 0.7);
    }

    if (role === Role.MOUTH_CLOSED) {
      opacity *= this.fClosedMouthAlpha;
    } else if (role === Role.MOUTH_POUT) {
      opacity *= this.fPoutAlpha;
    } else if (role === Role.MOUTH_TONGUE || part.cavityTongue) {
      // The inner tongue dims with pressed lips and hands over to the tongue-out layer.
      const clipped = part.meta.clipBy !== undefined && part.meta.clipBy !== '';
      opacity = this.tongue.innerAlpha(
        part.meta.opacity * fine.cavityAlpha,
        this.fOpenAlpha,
        this.fPoutBlend,
        clipped,
        this.fCavityShown
      );
    } else if (role === Role.MOUTH_CAVITY) {
      // The open lips stay solid when pressed; what shows between them dims.
      const dim = part.meta.id.startsWith('mouth_lip_open') ? 1 : fine.cavityAlpha;
      opacity *= this.fOpenAlpha * (1 - this.fPoutBlend) * dim;
    } else if (role === Role.MOUTH_TONGUE_OUT) {
      opacity = this.tongue.outLayerAlpha(
        part.meta.opacity,
        this.fOpenAlpha,
        this.tongue.hasOutLayer
      );
    } else if (role === Role.MOUTH_TEETH) {
      opacity *= this.fOpenAlpha * (1 - this.fPoutBlend) * fine.teethAlpha;
    } else if (role === Role.MOUTH_GENERIC) {
      opacity *= Math.max(0.15, this.fOpenAlpha) * fine.cavityAlpha;
    }

    if (role === Role.CAT_EAR && (part.meta.ledGlow ?? this.manifest?.capabilities.ledGlow)) {
      ledGlow = Math.max(0, (p.ParamCatEarGlow - 0.45) * 0.95);
    }
    if (role === Role.BUTTERFLY) {
      sparkleBoost = 0.25 + (smileL + smileR) * 0.2 + Math.abs(p.ParamCatEarBounce) * 0.35;
    }
    if (role === Role.FACE_BASE && !part.meta.roleAs) {
      // Avoid double-stacking shader cheek blush on rigs that already provide dedicated blush_L/R parts
      cheekBlush = rt.hasDedicatedBlush ? 0 : Math.max(0, p.ParamCheek);
      if (this.renderConfig.cheekCurve !== undefined)
        cheekBlush = Math.min(1, cheekBlush) ** this.renderConfig.cheekCurve;
    }
    if (role === Role.BLUSH) {
      opacity *= Math.max(0.15, Math.min(0.88, 0.2 + p.ParamCheek * 0.68));
    }
    if (
      role === Role.EYE_HIGHLIGHT_MAIN ||
      role === Role.EYE_HIGHLIGHT_SUB ||
      role === Role.EYE_STARRY
    ) {
      sparkleBoost = 0.7 + (smileL + smileR) * 0.35 + starry * 0.45;
    } else if (part.isIrisGlow) {
      sparkleBoost = 0.42 + (smileL + smileR) * 0.25 + starry * 0.35;
    } else if (part.isTailGlow) {
      sparkleBoost = 0.22 + Math.abs(p.ParamTailSway) * 0.25;
    }
    if (role === Role.NECK_SHADOW && !this.fCollarPinned) {
      opacity *= Math.max(0.35, Math.min(1.0, 0.72 - ay * 0.35));
    }
    if (part.meta.angleOpacity) {
      // With the head deformers switched off nothing turns the art, so the part stays as at rest.
      opacity *= angleFade(
        part.meta.angleOpacity,
        this.fTurnOn ? this.fAngleXDeg : 0,
        this.fTurnOn ? this.fAngleYDeg : 0
      );
    }

    const rootX = part.rootX;
    const rootY = part.rootY;
    const boxCx = b.x + b.w * 0.5;
    const boxCy = b.y + b.h * 0.5;
    const strandLag = part.hashPhase * 0.14;
    // Jelly eyes: the iris, pupil and highlights lag and squash with the eye-jelly physics,
    // scaled by the pack's render.eyeJelly.gain (1 when unset).
    const eyeJellyGain = this.renderConfig.eyeJelly?.gain ?? 1;
    const eyeJx = p.ParamEyeJellyX * eyeJellyGain;
    const eyeJy = p.ParamEyeJellyY * eyeJellyGain;
    const tailSpine =
      role === Role.WHALE_TAIL ? selectTailSpine(anchors.tailSpines, part.sideSign) : null;

    // Precompute unified shoulder/fin/headdress/hair parent anchors for zero-seam sub-parts
    const isLeftArm = part.sideSign >= 0;
    const armShX = isLeftArm
      ? anchors.hasArmL
        ? anchors.armLRootX
        : rootX
      : anchors.hasArmR
        ? anchors.armRRootX
        : rootX;
    const armShY = isLeftArm
      ? anchors.hasArmL
        ? anchors.armLRootY
        : rootY
      : anchors.hasArmR
        ? anchors.armRRootY
        : rootY;
    const armTopY = isLeftArm
      ? anchors.hasArmL
        ? anchors.armLTopY
        : b.y
      : anchors.hasArmR
        ? anchors.armRTopY
        : b.y;
    const armH = isLeftArm
      ? anchors.hasArmL
        ? anchors.armLH
        : Math.max(1, b.h)
      : anchors.hasArmR
        ? anchors.armRH
        : Math.max(1, b.h);

    // Shoulder position and the manual arm turn are constant over a sleeve.
    let armAngle = 0,
      liveShX = 0,
      liveShY = 0,
      shRoll = 0;
    if (role === Role.ARM_LIMB) {
      const param = isLeftArm ? p.ParamArmL : p.ParamArmR;
      const dir = isLeftArm ? -1 : 1;
      const sw = this.armSwing;
      const followDamp = 1 - (part.meta.followBody ?? 0);
      armAngle =
        ((fittings ? sleeveBreath(breath) : (breath - 0.5) * 0.048) +
          param * (param > 0 ? sw.out : sw.in)) *
          dir +
        skirtTurn * 0.058 * followDamp;
      if (sw.keepInFrame && armAngle * dir > 0)
        armAngle = easeOutward(armAngle * dir, this.armOutLimit[isLeftArm ? 0 : 1]) * dir;
      this.evalBodyPointInPlace(armShX, armShY, 1, true);
      liveShX = this.tmpX;
      liveShY = this.tmpY;
      const upper = Math.max(0, Math.min(1, (this.fBodyPivotY - armShY) / this.fUpperSpan));
      shRoll = bzRad * 0.52 * (0.32 + 0.68 * upper) * (this.poseSpan ? BODY_ROLL_SWING : 1);
    }
    const sideParentRootX = isLeftPart
      ? anchors.hasSideHairL
        ? anchors.sideHairLRootX
        : rootX
      : anchors.hasSideHairR
        ? anchors.sideHairRRootX
        : rootX;
    const sideParentRootY = isLeftPart
      ? anchors.hasSideHairL
        ? anchors.sideHairLRootY
        : rootY
      : anchors.hasSideHairR
        ? anchors.sideHairRRootY
        : rootY;
    const sideParentTopY = isLeftPart
      ? anchors.hasSideHairL
        ? anchors.sideHairLTopY
        : b.y
      : anchors.hasSideHairR
        ? anchors.sideHairRTopY
        : b.y;
    const sideParentH = isLeftPart
      ? anchors.hasSideHairL
        ? anchors.sideHairLH
        : Math.max(1, b.h)
      : anchors.hasSideHairR
        ? anchors.sideHairRH
        : Math.max(1, b.h);

    let finRootX = rootX;
    let finRootY = rootY;
    let finAxisX = 0;
    let finAxisY = -1;
    let finSpan = MIN_APPENDAGE_SPAN;
    if (projection === Role.CAT_EAR || projection === Role.HEAD_FIN) {
      const groupFrame =
        selectAppendageGroup(anchors.appendages, projection, part.sideSign) ??
        resolveSinglePartAppendageInto(
          rootX,
          rootY,
          b,
          projection,
          part.sideSign,
          this.appendageScratch
        );
      finRootX = groupFrame.rootX;
      finRootY = groupFrame.rootY;
      finAxisX = groupFrame.axisX;
      finAxisY = groupFrame.axisY;
      finSpan = groupFrame.axialSpan;
    }

    let twinRootX = rootX;
    let twinRootY = rootY;
    let twinSpan = MIN_APPENDAGE_SPAN;
    if (projection === Role.TWINTAIL) {
      const groupFrame =
        selectAppendageGroup(anchors.appendages, Role.TWINTAIL, part.sideSign) ??
        resolveSinglePartAppendageInto(
          rootX,
          rootY,
          b,
          Role.TWINTAIL,
          part.sideSign,
          this.appendageScratch
        );
      twinRootX = groupFrame.rootX;
      twinRootY = groupFrame.rootY;
      twinSpan = groupFrame.dropSpan;
    }

    let tuftFrame: TuftFrame | null = null;
    if (projection === Role.HAIR_BANGS || projection === Role.HAIR_SIDE) {
      if (part.tuftFrame !== undefined) {
        tuftFrame = part.tuftFrame;
      } else if (isTuftHairPart(projection, part.meta.hairMode, rootY, b)) {
        tuftFrame = resolveTuftFrameInto(rootX, rootY, b, this.tuftScratch);
      }
    }

    const hdRootX = !part.isBowHead && anchors.hasHeaddressBase ? anchors.headdressRootX : rootX;
    const hdRootY = !part.isBowHead && anchors.hasHeaddressBase ? anchors.headdressRootY : rootY;

    const bustSoft = this.fBustActive && part.bustMode === BustMode.SOFT;
    let bustRigidDx = 0;
    let bustRigidDy = 0;
    if (this.fBustActive && part.bustMode === BustMode.RIGID) {
      this.applyBustFieldInPlace(part.bustAnchorX, part.bustAnchorY);
      bustRigidDx = (this.tmpX - part.bustAnchorX) * 0.8;
      bustRigidDy = (this.tmpY - part.bustAnchorY) * 0.8;
    }

    const h9Chain = this.fTurnOn ? part.head9AxisDeformerChain : null;
    const h9ChainActive = h9Chain !== null && h9Chain.length > 0;

    const line = !seam && this.fMouthLine ? (part.mouthLine ?? null) : null;
    // Blend smoothly with roundness so crossing pucker=0.15 never snaps the outline.
    const roundGuard =
      role === Role.MOUTH_CAVITY ? smoothstep01(0, 0.4, this.fSingleTopologyRoundness) : 0;
    const lineGuard = !line
      ? 0
      : Math.max(roundGuard, 1 - smoothstep01(0.1, MOUTH_OPEN_BLEND_END, mouthOpen));
    const lineWeight =
      line && lineGuard > 0
        ? 1 - lineGuard * (1 - this.prepareMouthLine(part, line, dst, restOffset))
        : 1;
    const joinsNeck =
      role === Role.BODY_INNER ||
      role === Role.NECK_SHADOW ||
      role === Role.FACE_BASE ||
      role === Role.FACE_EXTRA;
    const neckJoin = joinsNeck ? this.neckJoin : undefined;
    const faceBaseBounds = !this.fJawMesh && joinsNeck ? rt.pFaceBase?.meta.bounds : undefined;
    // Where a rolled jaw's horizontal slope approaches a cell width, redirect along the neck axis.
    const neckJawWeight =
      role === Role.NECK_SHADOW && this.fJawMesh
        ? smoothstep01(
            0.5,
            1,
            (3 * Math.abs(this.fJawMeshDeltaPx * this.fSinHeadRoll)) / this.fJawMesh.width
          )
        : 0;

    const pendantGripMode =
      role === Role.PENDANT && part.meta.grip
        ? resolveEffectiveGripMode(part.meta.grip, true)
        : null;
    const pendantPlumb =
      role === Role.PENDANT &&
      !part.meta.grip?.at2 &&
      (pendantGripMode === null || pendantGripMode === 'pendulum' || pendantGripMode === 'rigid');
    const skipPropHandDeform =
      role === Role.PROP_HAND &&
      part.meta.grip !== undefined &&
      resolveEffectiveGripMode(part.meta.grip, false) === 'rigid' &&
      this.hasVisibleGripTarget(part.meta.grip);

    // Hoist part-constant trig, time oscillations, and skull anchor setup out of the vertex loop.
    let partRotCos = 1;
    let partRotSin = 0;
    let partRotCos2 = 1;
    let partRotSin2 = 0;
    let partBob = 0;
    let partSway = 0;
    let partTwinkle = 1;
    let partArmSwing = 0;
    let partCatEarPerk = 0;
    let propRootX = rootX;
    let propRootY = rootY;
    const hasTwintailSwing = Boolean(part.meta.swing);
    const catEarAnchor =
      this.skull.active &&
      (projection === Role.CAT_EAR || projection === Role.HEAD_FIN) &&
      !headAnchor;

    switch (projection) {
      case Role.STRAP: {
        const rad = ribbonTurn * 0.05;
        partRotCos = Math.cos(rad);
        partRotSin = Math.sin(rad);
        break;
      }
      case Role.HIP_POUCH: {
        const rad = skirtTurn * 0.03 + ribbonTurn * 0.04;
        partRotCos = Math.cos(rad);
        partRotSin = Math.sin(rad);
        break;
      }
      case Role.WAIST_RIBBON: {
        const rad = skirtTurn * 0.03 + ribbonTurn * 0.05;
        partRotCos = Math.cos(rad);
        partRotSin = Math.sin(rad);
        break;
      }
      case Role.RIBBON: {
        const rad = ribbonTurn * 0.06;
        partRotCos = Math.cos(rad);
        partRotSin = Math.sin(rad);
        break;
      }
      case Role.ARM_LIMB: {
        if (!hasArmDrape) {
          partRotCos = Math.cos(armAngle);
          partRotSin = Math.sin(armAngle);
          partRotCos2 = Math.cos(shRoll);
          partRotSin2 = Math.sin(shRoll);
        }
        break;
      }
      case Role.TWINTAIL: {
        if (!hasTwintailSwing) {
          const rad = p.ParamHairBack1 * -0.11;
          partRotCos = Math.cos(rad);
          partRotSin = Math.sin(rad);
        }
        break;
      }
      case Role.BUTTERFLY: {
        const sideSign = isLeftPart ? 1 : -1;
        const flutter = ((smileL + smileR) * 0.5 * 0.1 + p.ParamCatEarBounce * 0.19) * sideSign;
        partRotCos = Math.cos(flutter);
        partRotSin = Math.sin(flutter);
        break;
      }
      case Role.CAT_EAR:
      case Role.HEAD_FIN: {
        const sideSign = isLeftPart ? 1 : -1;
        partCatEarPerk = ((smileL + smileR) * 0.5 * 0.12 + p.ParamCatEarBounce * 0.17) * sideSign;
        break;
      }
      case Role.MAID_HEADDRESS: {
        if (part.isBowHead) {
          const bowRad =
            part.sideSign !== 0
              ? p.ParamCatEarBounce * 0.08 * part.sideSign
              : p.ParamCatEarBounce * 0.08;
          partRotCos = Math.cos(bowRad);
          partRotSin = Math.sin(bowRad);
        } else {
          const rad = p.ParamCatEarBounce * 0.025;
          partRotCos = Math.cos(rad);
          partRotSin = Math.sin(rad);
        }
        break;
      }
      case Role.EYE_STARRY: {
        partTwinkle =
          (0.62 + 0.08 * Math.sin(timeSec * 5.2 + (isLeftPart ? 0.8 : 0))) *
          starScale(this.fStarry);
        const starRot = Math.sin(timeSec * 2.4 + (isLeftPart ? 0.5 : 0)) * 0.07;
        partRotCos = Math.cos(starRot);
        partRotSin = Math.sin(starRot);
        break;
      }
      case Role.BROW: {
        const browAngle = isLeftPart ? p.ParamBrowLAngle : p.ParamBrowRAngle;
        const angleRad = browAngle * 0.22 * (isLeftPart ? -1 : 1);
        partRotCos = Math.cos(angleRad);
        partRotSin = Math.sin(angleRad);
        break;
      }
      case Role.AHOGE: {
        const rad = p.ParamAhoge * 0.36;
        partRotCos = Math.cos(rad);
        partRotSin = Math.sin(rad);
        break;
      }
      case Role.PROP_HEAD: {
        const rad = p.ParamAhoge * 0.045;
        partRotCos = Math.cos(rad);
        partRotSin = Math.sin(rad);
        break;
      }
      case Role.PROP_HAND: {
        if (!skipPropHandDeform) {
          const propSlot = classifyPropHandSlot(
            part.sideSign,
            rootX,
            this.fHeadBase0X,
            this.manifest?.canvasWidth ?? 1024
          );
          const slotRoot = anchors.propHandSlots?.[propSlot];
          if (slotRoot) {
            propRootX = slotRoot.rootX;
            propRootY = slotRoot.rootY;
          }
          partArmSwing =
            propSlot === 'C'
              ? 0.5 * (p.ParamArmL + p.ParamArmR)
              : propSlot === 'R'
                ? p.ParamArmR
                : p.ParamArmL;
          partBob = -this.fBreath * 3.2;
          partSway = p.ParamRibbonSway * 5.0;
          const rad = partArmSwing * 0.14;
          partRotCos = Math.cos(rad);
          partRotSin = Math.sin(rad);
        }
        break;
      }
      case Role.PROP_FLOAT: {
        partBob = Math.sin(timeSec * 2.4 + part.hashPhase * 4.2) * 5.2;
        partSway = Math.cos(timeSec * 1.6 + part.hashPhase * 2.8) * 2.4;
        const tilt = Math.sin(timeSec * 1.9 + part.hashPhase * 3.5) * 0.042 + this.fAzRad * 0.25;
        partRotCos = Math.cos(tilt);
        partRotSin = Math.sin(tilt);
        break;
      }
      case Role.PENDANT: {
        if (pendantPlumb && pendantGripMode !== 'rigid' && this.fPendantSwing !== 0) {
          partRotCos = Math.cos(this.fPendantSwing);
          partRotSin = Math.sin(this.fPendantSwing);
        }
        break;
      }
    }

    if (headAnchor) {
      // Worn on the head and stiff: the whole part takes the head surface's motion at its seat.
      const worn = this.renderConfig.headSolid?.headwear;
      const at = headAnchor.at;
      this.skull.anchorAt(at[0], at[1], 0, false);
      if (worn) this.skull.anchorDepth = worn.depth / this.poseSpan;
      this.skullRole = setSkullRoleDepth(this.skull, HEAD_ANCHOR_ROLE[headAnchor.kind]);
    } else if (catEarAnchor) {
      // A headband ear is stiff: it moves as one piece with the hair it stands on, at
      // the crown just above its root, instead of shearing across the turning fringe.
      this.skull.anchorAt(finRootX, finRootY, CAT_EAR_SEAT);
    }

    try {
      let pendantRootDx = 0;
      let pendantRootDy = 0;
      if (pendantPlumb) {
        this.applyHeadTransformInPlace(rootX, rootY, 0.35, 0.35, 0.04);
        pendantRootDx = this.tmpX - rootX;
        pendantRootDy = this.tmpY - rootY;
      }

      const twinParallaxX =
        projection === Role.TWINTAIL
          ? -0.34 + axFlat * (isLeftPart ? 1 : -1) * 0.08 + part.hashPhase * 0.03
          : 0;
      let twinLiveRootX = 0;
      let twinLiveRootY = 0;
      if (projection === Role.TWINTAIL) {
        if (hasTwintailSwing) {
          if (this.skull.active && this.skull.solid) {
            this.placeOnCrown(twinRootX, twinRootY, twinRootX, twinRootY);
          } else {
            const prevRole = this.skullRole;
            const prevDepth = this.skull.simpleDepth;
            this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
            this.applyHeadTransformInPlace(twinRootX, twinRootY, 0, 0, 0);
            this.skullRole = restoreSkullRoleDepth(this.skull, prevRole, prevDepth);
          }
          twinLiveRootX = this.tmpX;
          twinLiveRootY = this.tmpY;
        } else if (part.meta.group !== 'accessory' && this.fHeadOwnRoll !== 0) {
          this.applyHeadTransformInPlace(twinRootX, twinRootY, twinParallaxX, -0.22, 0.045);
          twinLiveRootX = this.tmpX;
          twinLiveRootY = this.tmpY;
        }
      }

      const eyeGaze =
        role === Role.EYE_IRIS ||
        role === Role.EYE_PUPIL ||
        role === Role.EYE_HIGHLIGHT_MAIN ||
        role === Role.EYE_HIGHLIGHT_SUB
          ? this.gazeTravelFor(isLeftPart)
          : null;
      const starTx =
        role === Role.EYE_STARRY ? starTravelX(this.renderConfig.eyeGaze, ownPupil) : 0;
      const starTy =
        role === Role.EYE_STARRY ? starTravelY(this.renderConfig.eyeGaze, ownPupil) : 0;
      const eyeScleraBounds =
        this.fLashBend && (role === Role.EYE_LASHES_UPPER || role === Role.EYE_LASHES_LOWER)
          ? (isLeftPart ? rt.pEyeLSclera : rt.pEyeRSclera)?.meta.bounds
          : undefined;
      const eyeLidInnerSide =
        this.fLashBend && role === Role.EYE_LASHES_UPPER ? this.lidInnerSide(isLeftPart) : 0;
      const twinHeadRoll =
        projection === Role.TWINTAIL && hasTwintailSwing
          ? Math.atan2(this.fSinHeadRoll, this.fCosHeadRoll)
          : 0;

      for (let i = 0; i < base.length; i += 2) {
        const bx0 = restOffset ? base[i] + restOffset[i] : base[i];
        const by0 = restOffset ? base[i + 1] + restOffset[i + 1] : base[i + 1];
        const u = uvs[i];
        const v = uvs[i + 1];

        let x = bx0;
        let y = by0;
        let overlayDrop = 0;
        if (bustSoft) {
          this.applyBustFieldInPlace(bx0, by0);
          x = this.tmpX;
          y = this.tmpY;
        } else {
          x += bustRigidDx;
          y += bustRigidDy;
        }
        const h9StartX = x;
        const h9StartY = y;
        this.h9LocalSet = false;

        switch (projection) {
          case 'hat-solid':
          case 'hat-clip':
          case 'hat-band':
          case 'hat-ribbon': {
            const q = this.headwear.map(projection, x, y);
            x = q[0];
            y = q[1];
            break;
          }
          case 'skirt-cord':
          case 'skirt-first':
          case 'skirt-second': {
            this.skirtSurface.map(projection, x, y);
            this.evalBodyPointInPlace(this.skirtSurface.x, this.skirtSurface.y, 1, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.BODY_INNER: {
            const dress = this.renderConfig.skirtDrape;
            if (dress && by0 >= dress.waist[1]) {
              if (by0 >= dress.feet) {
                x = bx0;
                y = by0;
                break;
              }
              this.skirtSurface.map('skirt-centre', x, y);
              this.evalBodyPointInPlace(this.skirtSurface.x, this.skirtSurface.y, 1, true);
              const fixed = this.skirtSurface.planted;
              x = this.tmpX + (bx0 - this.tmpX) * fixed;
              y = this.tmpY + (by0 - this.tmpY) * fixed;
              break;
            }
            if (fittings) {
              this.evalBodyPointInPlace(x, y, 1, true);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            if (by0 < this.fNeckCollarY) {
              this.applyNeckDeformInPlace(x, y);
              x = this.tmpX;
              y = this.tmpY;
              const hang = this.fCollarPinned ? (this.manifest?.faceTurn?.shape?.neckHang ?? 0) : 0;
              const jawY = hang ? this.jawYAt(bx0) : NaN;
              const top = jawY === jawY ? this.artTopAt(part, bx0) : NaN;
              if (top === top) {
                // The neck runs up under the jaw. The top of each column keeps its offset
                // from the jaw above it and the column stretches evenly down to the collar,
                // so however far the head lifts no gap opens under the chin, and at rest
                // nothing moves.
                const nx = x,
                  ny = y;
                this.faceRestToLiveInPlace(bx0, jawY);
                const target = this.tmpY + (top - jawY);
                this.applyNeckDeformInPlace(bx0, top);
                const t = Math.max(
                  0,
                  Math.min(1, (by0 - top) / Math.max(1, this.fNeckCollarY - top))
                );
                y = ny + (target - this.tmpY) * (1 - t) * hang;
                x = nx;
              }
              if (this.neckJoin) {
                const outer =
                  Math.min(1, Math.abs(this.fAzRad) * 4) *
                  Math.max(
                    0,
                    Math.min(1, (Math.abs(bx0 - this.fNeckBase0X) / this.poseSpan - 0.65) / 1.15)
                  );
                this.evalBodyPointInPlace(bx0, by0, 1, true);
                x += (this.tmpX - x) * outer;
                y += (this.tmpY - y) * outer;
              }
            } else {
              const chestBell = Math.sin(
                Math.min(1, Math.max(0, (by0 - this.fChestTopY) / 240)) * Math.PI
              );
              x += (u - 0.5) * chestBell * breath * 4.8;
              this.evalBodyPointInPlace(x, y, 1.0, true);
              x = this.tmpX;
              y = this.tmpY;
            }
            break;
          }
          case Role.BODY_GENERIC: {
            if (part.isNeckSubPart && by0 < this.fNeckCollarY) {
              this.applyNeckDeformInPlace(x, y);
              x = this.tmpX;
              y = this.tmpY;
            } else {
              const chestBell = Math.sin(Math.min(1, Math.max(0, v)) * Math.PI);
              x += (u - 0.5) * chestBell * breath * 3.8;
              this.evalBodyPointInPlace(x, y, 1.0, true);
              x = this.tmpX;
              y = this.tmpY;
            }
            break;
          }
          case Role.JACKET_TORSO: {
            const lapelSpread = (u - 0.5) * (breath * 7.8 + Math.abs(bx) * 3.5) * (0.35 + v * 0.65);
            const hemFloat = p.ParamSkirtSway * 7.0 * v * Math.sqrt(v);
            x += lapelSpread + hemFloat;
            this.evalBodyPointInPlace(x, y, 1.1, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.SKIRT_PLEATED: {
            // Layered skirts share a single surface, even when a panel is cropped to its own texture.
            const shared = anchors.hasSkirtBounds && this.layout.worldSkirt;
            const su = shared ? unit01((bx0 - anchors.skirtX) / anchors.skirtW) : u;
            const sv = shared ? unit01((by0 - anchors.skirtY) / anchors.skirtH) : v;
            evalCubicWarpDeltaInto(su, sv, this.skirtWarpDx, this.skirtWarpDy, this.warpOut);
            x += this.warpOut[0];
            y += this.warpOut[1];
            this.evalBodyPointInPlace(x, y, 1.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.CLOTH_SWAY: {
            // Sample the shared 4x4 Bézier skirt field so panels, gold trim,
            // petticoats and the apron follow the same pose.
            if (anchors.hasSkirtBounds) {
              const su = Math.max(0, Math.min(1, (bx0 - anchors.skirtX) / anchors.skirtW));
              const svRaw = (by0 - anchors.skirtY) / anchors.skirtH;
              const sv = Math.max(0, Math.min(1, svRaw));
              evalCubicWarpDeltaInto(su, sv, this.skirtWarpDx, this.skirtWarpDy, this.warpOut);
              let dxSkirt = this.warpOut[0];
              let dySkirt = this.warpOut[1];
              if (svRaw > 1) {
                const o = svRaw - 1;
                const e = o / (1 + 0.45 * o);
                // Sway-only row difference keeps breath from flaring below sv = 1 while matching
                // the cubic Bezier hem slope 3 * (row3 - row2) continuously across sv = 1.
                const dRowX = evalBezierPath1D(
                  su,
                  this.skirtSwayRowDiff[0],
                  this.skirtSwayRowDiff[1],
                  this.skirtSwayRowDiff[2],
                  this.skirtSwayRowDiff[3]
                );
                const dRowY = evalBezierPath1D(
                  su,
                  this.skirtWarpDy[12] - this.skirtWarpDy[8],
                  this.skirtWarpDy[13] - this.skirtWarpDy[9],
                  this.skirtWarpDy[14] - this.skirtWarpDy[10],
                  this.skirtWarpDy[15] - this.skirtWarpDy[11]
                );
                dxSkirt += 3 * e * dRowX;
                dySkirt += 3 * e * dRowY;
              }
              const panelMult = part.isSkirtPanel ? 1 + strandLag * 0.35 : 1.0;
              x += dxSkirt * panelMult;
              y += dySkirt;
              if (part.isSkirtRibbon) {
                const tipPow = v * Math.sqrt(v);
                x += p.ParamRibbonSway * 10 * tipPow;
                y -= Math.abs(p.ParamRibbonSway) * 2.5 * tipPow;
              }
            } else {
              const midW = Math.sin(v * Math.PI * 0.85);
              const tipPow = v * Math.sqrt(v);
              x += p.ParamSkirtSway * (18 * midW + 26 * tipPow) + p.ParamRibbonSway * 8 * tipPow;
              y -= Math.abs(p.ParamSkirtSway) * 5.2 * tipPow;
            }
            const depthScale = part.isBackLayer ? 0.94 : 1.05;
            this.evalBodyPointInPlace(x, y, depthScale, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.STRAP: {
            const isLeft = part.sideSign >= 0;
            const tipPow = Math.pow(v, 1.55);
            x += p.ParamRibbonSway * 22 * tipPow + (isLeft ? 1 : -1) * breath * 2.2 * tipPow;
            y -= Math.abs(p.ParamRibbonSway) * 4.5 * tipPow;
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.evalBodyPointInPlace(this.tmpX, this.tmpY, 1.14, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.HIP_POUCH: {
            const pouchWeight = Math.min(1, v / 0.42);
            const ribbonExtra = Math.pow(Math.max(0, (v - 0.32) / 0.68), 1.45);
            x += p.ParamSkirtSway * 14 * pouchWeight + p.ParamRibbonSway * 32 * ribbonExtra;
            y -= Math.abs(p.ParamRibbonSway) * 5.5 * ribbonExtra;
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.evalBodyPointInPlace(this.tmpX, this.tmpY, 1.12, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.WAIST_RIBBON: {
            const midW = Math.sin(v * Math.PI * 0.85);
            const tipPow = Math.pow(Math.max(0, (v - 0.16) / 0.84), 1.45);
            x +=
              (p.ParamSkirtSway * 16 * midW +
                p.ParamRibbonSway * 38 * tipPow +
                breath * 3.0 * tipPow) *
              (1 + strandLag * 0.25);
            y -= Math.abs(p.ParamRibbonSway) * 7.5 * tipPow;
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.evalBodyPointInPlace(this.tmpX, this.tmpY, 1.09, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.RIBBON: {
            const tipPow = Math.pow(v, 1.35);
            x +=
              (Math.sin(v * Math.PI) * p.ParamSkirtSway * 10 + p.ParamRibbonSway * 34 * tipPow) *
              (1 + strandLag * 0.25);
            y -= Math.abs(p.ParamRibbonSway) * 6.5 * tipPow;
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.evalBodyPointInPlace(this.tmpX, this.tmpY, 0.96, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.WHALE_TAIL: {
            const spine = tailSpine!;
            if (spine.mode === 'radial') {
              const tailSway = p.ParamTailSway;
              const dx = x - spine.rootX;
              const dy = y - spine.rootY;
              const r = Math.hypot(dx, dy);
              const s = Math.min(1, r / spine.maxRadius);
              const ux = r > 1e-3 ? dx / r : 0;
              const uy = r > 1e-3 ? dy / r : 1;
              const tx = -uy;
              const ty = ux;
              const wave1 = Math.sin(s * Math.PI * 1.15);
              const sTip = Math.pow(s, 1.55);
              const travelingWave = this.fTailTravelActive
                ? Math.sin(s * Math.PI * 1.75 - timeSec * 2.1) *
                  (2.6 + Math.abs(tailSway) * 5.5) *
                  s
                : 0;
              const dTang =
                (18 * tailSway + 6 * bx) * wave1 + (32 * tailSway - 8 * bx) * sTip + travelingWave;
              const dRad = -5.5 * tailSway * tailSway * sTip + 3.5 * (breath - 0.5) * s;

              x += tx * dTang + ux * dRad;
              y += 0.65 * ty * dTang + uy * dRad;
              const rotBase = 0.06 * bx - 0.12 * tailSway;
              this.rotate2DInPlace(x, y, spine.rootX, spine.rootY, rotBase * Math.min(1, 1.35 * s));
              this.evalBodyPointInPlace(this.tmpX, this.tmpY, 0.92, true);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            // Continuous 3-stage S-wave along the shared tail spine across base/mid_1/mid_2/fin_L/fin_R/glow
            // (exact continuity at every overlapping pixel — zero seam, zero glow drift!)
            const proj = (x - spine.rootX) * spine.dirX + (y - spine.rootY) * spine.dirY;
            const s = Math.max(0, Math.min(1, proj / spine.maxProj));
            const wave1 = Math.sin(s * Math.PI * 1.15);
            const sTip = Math.pow(s, 1.55);
            const travelingWave = this.fTailTravelActive
              ? Math.sin(s * Math.PI * 1.75 - timeSec * 2.1) *
                (2.6 + Math.abs(p.ParamTailSway) * 5.5) *
                s
              : 0;
            const amp1 = (p.ParamTailSway * 22 + bx * 8.0) * wave1;
            const amp2 = (p.ParamTailSway * 40 - bx * 10.0) * sTip;
            const dispPerp = amp1 + amp2 + travelingWave;
            const dispSpine = -Math.abs(p.ParamTailSway) * 6.5 * sTip + (breath - 0.5) * 3.5 * s;

            x += spine.perpX * dispPerp + spine.dirX * dispSpine;
            y += spine.perpY * dispPerp + spine.dirY * dispSpine;
            const rotBase = bx * 0.06 - p.ParamTailSway * 0.14;
            this.rotate2DInPlace(x, y, spine.rootX, spine.rootY, rotBase * Math.min(1, s * 1.35));
            this.evalBodyPointInPlace(this.tmpX, this.tmpY, 0.92, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.ARM_LIMB: {
            // All arm sub-parts (arm, puff, cuff, hand) share the exact shoulder pivot & armV!
            const drape = part.meta.drape;
            // Loose sleeve cloth (drape weight) swings on its own and keeps hanging while the arm turns;
            // without a drape map the whole lower arm sways a little as before.
            const drapeW = part.drapeWeights
              ? part.drapeWeights[i / 2]
              : drape
                ? sampleDrape(
                    drape,
                    (bx0 - part.meta.bounds.x) / part.meta.bounds.w,
                    (by0 - part.meta.bounds.y) / part.meta.bounds.h
                  )
                : 0;
            if (hasArmDrape) {
              if (drapeW > 0) {
                const swing = drapeOffset * drapeW;
                x += swing;
                y -= Math.abs(swing) * 0.16 * drapeW;
              }
            } else {
              const armV = Math.max(0, Math.min(1, (by0 - armTopY) / armH));
              x +=
                p.ParamRibbonSway * 9.5 * Math.pow(armV, 1.65) * (1 - (part.meta.followBody ?? 0));
            }

            const follow = part.meta.followBody;
            if (follow === 1 && drapeW === 0) {
              this.evalBodyPointInPlace(x, y, 1, true);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            // Gravity: the hem takes only part of the arm's turn, so it keeps hanging down.
            const preX = x;
            const preY = y;
            if (hasArmDrape) {
              this.rotate2DInPlace(x, y, armShX, armShY, armAngle * (1 - 0.6 * drapeW));
            } else {
              this.rotate2DCosSinInPlace(x, y, armShX, armShY, partRotCos, partRotSin);
            }
            const swungX = this.tmpX;
            const swungY = this.tmpY;
            const armLocalX = swungX - armShX;
            const armLocalY = swungY - armShY;

            if (hasArmDrape) {
              this.rotate2DInPlace(armLocalX, armLocalY, 0, 0, shRoll * (1 - 0.5 * drapeW));
            } else {
              this.rotate2DCosSinInPlace(armLocalX, armLocalY, 0, 0, partRotCos2, partRotSin2);
            }
            x = liveShX + this.tmpX;
            y = liveShY + this.tmpY;
            // An arm laid against the body (a hand on the chest, an arm hugging something) is in
            // contact with the torso: each point goes where the torso under it goes, instead of
            // hanging rigidly from the shoulder while the chest turns away beneath the hand.
            // The part touching the body does not turn about the shoulder either (that would slide
            // the hand across the chest); loose hem cloth keeps its own swing and half its hang.
            if (follow) {
              const own = 1 - follow * (1 - drapeW);
              this.evalBodyPointInPlace(
                preX + (swungX - preX) * own,
                preY + (swungY - preY) * own,
                1.0,
                true
              );
              const k = follow * (1 - 0.5 * drapeW);
              x += (this.tmpX - x) * k;
              y += (this.tmpY - y) * k;
            }
            break;
          }
          case Role.LOWER_BODY: {
            this.evalBodyPointInPlace(x, y, 0.98, false);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.CHEST_ACCESSORY: {
            if (fittedPanel) {
              this.evalBodyPointInPlace(x, y, 1, true);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            x += (u - 0.5) * breath * 2.8;
            const depthScale = part.isBackLayer ? 0.94 : 1.04;
            this.evalBodyPointInPlace(x, y, depthScale, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.NECK_SHADOW: {
            const jawY = this.fCollarPinned ? this.jawYAt(x) : NaN;
            if (jawY === jawY) {
              // The jaw's cast shadow on a collar-pinned neck: each column hangs from the
              // jaw point above it, so the shadow's edge stays parallel to the jawline as
              // the head turns and tilts, and the jaw never uncovers its top.
              const anchorY = jawY - 2;
              this.faceRestToLiveInPlace(x, anchorY);
              // Looking up, more of the neck shows under the jaw and the jaw's shadow on it
              // deepens with it (faceTurn.shape.jawShadowUp).
              const reach =
                1 + (this.manifest?.faceTurn?.shape?.jawShadowUp ?? 0) * Math.max(0, this.fAy);
              const below = (y - anchorY) * reach;
              x = this.tmpX - below * this.fSinHeadRoll;
              y = this.tmpY + below * this.fCosHeadRoll;
              break;
            }
            const jawDy = this.jawDeltaY(bx0, by0, faceBaseBounds);
            const neckDy = jawDy * neckJawWeight;
            this.applyNeckDeformInPlace(x + ax * 4.5, y - ay * 4.5 + neckDy);
            x = this.tmpX - (jawDy - neckDy) * this.fSinHeadRoll;
            y = this.tmpY + (jawDy - neckDy) * this.fCosHeadRoll;
            break;
          }
          case Role.TWINTAIL: {
            const sideSign = isLeftPart ? 1 : -1;
            const gv = Math.max(0, Math.min(1, (by0 - twinRootY) / twinSpan));
            const midW = Math.sin(gv * Math.PI * 0.9);
            const tipW = Math.pow(gv, 1.65);
            const asym = (isLeftPart ? 1.06 : 0.94) * (1 + strandLag * 0.25);
            const sway1 = (p.ParamHairBack1 * 22 + p.ParamHairSide1 * 10) * asym;
            const sway2 = (p.ParamHairBack2 * 48 + p.ParamHairSide2 * 18) * asym;
            const outwardBreath =
              sideSign * (breath * 5.5 + Math.abs(p.ParamHairBack2) * 8.0) * tipW;
            const swing = part.meta.swing;
            if (swing) {
              // One piece from the shared root: a little of the twintail's own bend, then the whole
              // strand turns about its root by the hair pendulum (plus body roll and part of the head
              // roll) and is seated on the live root on the moving head.
              const bend = swing.bend ?? SWING_BEND;
              x += (sway1 * midW + sway2 * tipW) * bend + outwardBreath;
              y -= Math.abs(sway2) * 0.14 * tipW * bend;
              const free0 = Math.min(
                1,
                Math.hypot(bx0 - twinRootX, by0 - twinRootY) / (twinSpan * SWING_STIFF_ROOT)
              );
              const free = free0 * free0 * (3 - 2 * free0);
              const hanging =
                -(p.ParamHairBack1 * 0.6 + p.ParamHairBack2 * 0.4) * swing.amp * asym +
                this.fBodyRollAtHead +
                this.fHeadOwnRoll * (swing.follow ?? SWING_FOLLOW);
              const theta = twinHeadRoll + (hanging - twinHeadRoll) * free;
              this.rotate2DInPlace(x, y, twinRootX, twinRootY, theta);
              x = twinLiveRootX + (this.tmpX - twinRootX);
              y = twinLiveRootY + (this.tmpY - twinRootY);
              break;
            }
            x += sway1 * midW + sway2 * tipW + outwardBreath;
            y -= Math.abs(sway2) * 0.14 * tipW;
            this.rotate2DCosSinInPlace(x, y, twinRootX, twinRootY, partRotCos, partRotSin);
            if (part.meta.group === 'accessory') {
              // A ribbon tied to a hat or hair ornament: its knot rides with the crown, only the tails lag behind.
              this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0, 0, 0);
            } else {
              this.applyHeadTransformInPlace(this.tmpX, this.tmpY, twinParallaxX, -0.22, 0.045);
              if (this.fHeadOwnRoll !== 0) {
                const f0 = Math.min(
                  1,
                  Math.hypot(bx0 - twinRootX, by0 - twinRootY) / (twinSpan * SWING_STIFF_ROOT)
                );
                const free = f0 * f0 * (3 - 2 * f0);
                this.rotate2DInPlace(
                  this.tmpX,
                  this.tmpY,
                  twinLiveRootX,
                  twinLiveRootY,
                  -this.fHeadOwnRoll * 0.7 * free
                );
              }
            }
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.BUTTERFLY: {
            const wingStretch = 1 + p.ParamCatEarBounce * 0.06;
            x = rootX + (x - rootX) * wingStretch;
            y = rootY + (y - rootY) * (1 + Math.abs(p.ParamCatEarBounce) * 0.04);
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.applyHeadTransformInPlace(this.tmpX, this.tmpY, -0.22, 0.06, 0.05);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.BACK_HAIR_WARP: {
            if (part.strand && part.strandAt) {
              const at = part.strandAt[i >> 1];
              if (this.skull.rear.active) {
                part.strand.mapBound(bx0, by0, at, i, this.xy);
                this.drapeRear(this.xy[0], this.xy[1], bx0, by0);
                part.strand.takeUp(at, this.xy, i);
                x = this.tmpX + this.xy[0];
                y = this.tmpY + this.xy[1];
                break;
              }
              part.strand.map(bx0, by0, at, this.xy);
              x = this.xy[0];
              y = this.xy[1];
            } else if (this.layers.strands.length) {
              // The inner back hair between the strands: short, lying on the back, swinging least.
              x += this.innerBackSway(by0, p);
            } else {
              evalCubicWarpDeltaInto(u, v, this.backHairWarpDx, this.backHairWarpDy, this.warpOut);
              x += this.warpOut[0];
              y += this.warpOut[1];
              if (this.skull.active) {
                const free =
                  1 -
                  (1 - this.skull.strandWeight(bx0, by0)) *
                    Math.min(1, 4 * (Math.abs(p.ParamHairBack1) + Math.abs(p.ParamHairBack2)));
                x = bx0 + (x - bx0) * free;
                y = by0 + (y - by0) * free;
              }
            }
            this.applyHeadTransformInPlace(x, y, 0, 0, 0);
            const layer = part.meta.globeLayer;
            const globeW = this.skull.active && !layer ? this.globeWeights(part) : null;
            if (this.skull.active && (part.strand || (layer && layer !== 'fill'))) {
              this.blendHairRim(x, y, by0, layer === 'behind');
            }
            if (globeW) {
              // The globe: the outline keeps its place on the head; inside, the hair turns by
              // the back of the head's field and rolls out from behind.
              // Only the head is a globe: from the neck down the hanging lengths move as one sheet.
              const below = Math.max(
                0,
                Math.min(1, (by0 - this.fNeckBase0Y + 0.6 * this.poseSpan) / (1.2 * this.poseSpan))
              );
              const w = 1 - (1 - globeW[i >> 1]) * (1 - below * below * (3 - 2 * below));
              // The outline is the head's silhouette, shared with the side locks lying along it:
              // it moves as they do there, so front and back hair stay one outline.
              const bx = this.tmpX,
                by = this.tmpY;
              const role = this.skullRole;
              const depth = this.skull.simpleDepth;
              this.skullRole = setSkullRoleDepth(this.skull, Role.HAIR_SIDE);
              this.skull.outline = true;
              this.applyHeadTransformInPlace(x, y, 0, 0, 0);
              this.skull.outline = false;
              this.skullRole = restoreSkullRoleDepth(this.skull, role, depth);
              const rx = this.tmpX,
                ry = this.tmpY;
              this.tmpX = rx + (bx - rx) * w;
              this.tmpY = ry + (by - ry) * w;
            }
            this.relaxHairInPlace(by0, bx0);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.HAIR_BACK_STRAND: {
            // Unified global vertical coordinate gv across hair_back_core + _upper + _lower + sheen!
            // Paired _upper/_lower strands share the exact same column phase -> zero horizontal tear!
            const gv = anchors.hasBackHairBounds
              ? Math.max(0, Math.min(1, (by0 - anchors.backHairTopY) / anchors.backHairH))
              : v;
            const midW = Math.sin(gv * Math.PI * 0.88);
            const tipW = Math.pow(gv, 1.6);
            const phaseScale = 1 + strandLag * 0.55;
            const sway1 = p.ParamHairBack1 * 18 * phaseScale;
            const sway2 = p.ParamHairBack2 * 36 * phaseScale;
            const sideSpread = ((bx0 - this.fHeadBase0X) / 220) * breath * 5.0 * tipW;
            x += sway1 * midW + sway2 * tipW + sideSpread;
            y -= Math.abs(sway2) * 0.15 * tipW;
            if (this.skull.active) {
              const free =
                1 -
                (1 - this.skull.strandWeight(bx0, by0)) *
                  Math.min(1, 4 * (Math.abs(p.ParamHairBack1) + Math.abs(p.ParamHairBack2)));
              x = bx0 + (x - bx0) * free;
              y = by0 + (y - by0) * free;
            }
            this.applyHeadTransformInPlace(x, y, 0, 0, 0);
            this.relaxHairInPlace(by0, bx0);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.CAT_EAR:
          case Role.HEAD_FIN: {
            const sideSign = isLeftPart ? 1 : -1;
            const squash = 1 + p.ParamCatEarBounce * 0.055;
            const flex = evalCantileverFlexInto(
              bx0,
              by0,
              finRootX,
              finRootY,
              finAxisX,
              finAxisY,
              finSpan,
              EAR_DEAD_ZONE,
              this.flexScratch
            ).wMid;
            y = finRootY + (y - finRootY) * (1 + (squash - 1) * flex);
            if (this.skull.active) {
              // Pin the base, taper only the free tip of the receding ear. A headband ear is a
              // flat plate facing forward: turned away it narrows, turned toward the viewer it
              // keeps its width instead of swelling past it.
              const near = -this.fTurnX * sideSign * flex;
              x += (x - finRootX) * Math.min(0, near) * CAT_EAR_FAR_NARROW;
              y += (y - finRootY) * near * 0.085;
            }
            this.rotate2DInPlace(x, y, finRootX, finRootY, partCatEarPerk * flex);
            x = this.tmpX;
            y = this.tmpY;
            this.applyHeadTransformInPlace(x, y, -0.14, 0.1, 0.05);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MAID_HEADDRESS: {
            const edgeFlex = Math.pow(Math.abs(u - 0.5) * 2, 1.4);
            if (part.isBowHead) {
              x = rootX + (x - rootX) * (1 + p.ParamCatEarBounce * 0.045);
              y += p.ParamCatEarBounce * 2.6 * edgeFlex;
              const bowSin = part.sideSign !== 0 ? partRotSin : u < 0.5 ? -partRotSin : partRotSin;
              this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, bowSin);
            } else {
              y += p.ParamCatEarBounce * 2.0 * edgeFlex - breath * 1.0 * (1 - v);
              this.rotate2DCosSinInPlace(x, y, hdRootX, hdRootY, partRotCos, partRotSin);
            }
            this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0, 0, 0);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EAR: {
            this.applyHeadTransformInPlace(x, y, -0.32, -0.18, 0.04);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.FACE_BASE: {
            evalCubicWarpDeltaInto(u, v, this.faceWarpDx, this.faceWarpDy, this.warpOut);
            x += this.warpOut[0];
            y += this.warpOut[1] + this.jawDeltaY(bx0, by0);
            const chinLock = 1 - Math.pow(Math.max(0, (v - 0.58) / 0.42), 1.5) * 0.68;
            this.skull.fairing = true;
            this.applyHeadTransformInPlace(x, y, 0.42 * chinLock, 0.36 * chinLock, 0.055);
            this.skull.fairing = false;
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.FACE_EXTRA: {
            overlayDrop = this.jawDeltaY(bx0, by0, faceBaseBounds);
            this.applyHeadTransformInPlace(x, y + overlayDrop, 0.45, 0.38, 0.05);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.BLUSH: {
            x += (u - 0.5) * cheekPuff * 4.5;
            y -= sneer * 2.4; // the cheeks rise with a wrinkled nose
            this.applyHeadTransformInPlace(x, y, 0.58, 0.52, 0.052);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.NOSE: {
            wrinkleNoseInto(x, y, boxCx, boxCy, sneer, this.xy);
            this.applyHeadTransformInPlace(this.xy[0], this.xy[1], 0.88, 0.78, 0.04, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.GLASSES: {
            this.applyHeadTransformInPlace(x, y, 0.84, 0.76, 0.045, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_SCLERA: {
            const open = isLeftPart ? openL : openR;
            const smile = isLeftPart ? smileL : smileR;
            const eyeCy = this.fLashBend ? this.shutLineY(isLeftPart, x, open) : b.y + b.h * 0.58;
            const lidScaleY = 0.05 + Math.max(0.04, open) * 0.95;
            y = eyeCy + (y - eyeCy) * lidScaleY;
            if (smile > 0.01 && v > 0.5) {
              const arch = evalBezierPath1D(u, 0, 1.0, 1.0, 0);
              const room = lid.lowerLift;
              y -= smile * 4.2 * arch * ((v - 0.5) / 0.5) * room;
            }
            this.applyHeadTransformInPlace(x, y, 0.72, 0.68, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_IRIS: {
            const eg = eyeGaze!;
            const hasIndependentPupil = isLeftPart
              ? this.hasIndependentPupilsL
              : this.hasIndependentPupilsR;
            const open = isLeftPart ? openL : openR;
            const irisScaleY = lookY >= 0 ? eg.irisUpY : eg.irisDownY;
            const jellyX = hasIndependentPupil ? 0.9 : 1.2;
            const jellyY = hasIndependentPupil ? 0.8 : 1.0;
            const gazeX =
              lookX * eg.irisX * anchors.eyeGazeScaleX +
              eyeJx * jellyX * Math.max(0.55, anchors.eyeGazeScaleX);
            const gazeY =
              -lookY * irisScaleY * anchors.eyeGazeScaleY +
              eyeJy * jellyY * Math.max(0.55, anchors.eyeGazeScaleY);
            const pupilScale = open > 1.02 ? 1 - (open - 1.02) * 0.2 : 1.0;
            const jellySquashX = hasIndependentPupil
              ? 1 + eyeJx * 0.032 - eyeJy * 0.024
              : 1 + eyeJx * 0.038 - eyeJy * 0.028;
            const jellySquashY = hasIndependentPupil
              ? 1 - eyeJx * 0.024 + eyeJy * 0.036
              : 1 - eyeJx * 0.028 + eyeJy * 0.042;
            x = boxCx + (x - boxCx) * pupilScale * jellySquashX + gazeX;
            y = boxCy + (y - boxCy) * pupilScale * jellySquashY + gazeY;
            this.applyHeadTransformInPlace(x, y, 0.74, 0.69, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_PUPIL: {
            const eg = eyeGaze!;
            const open = isLeftPart ? openL : openR;
            const pupilScaleY = lookY >= 0 ? eg.pupilUpY : eg.pupilDownY;
            const gazeX =
              lookX * eg.pupilX * anchors.eyeGazeScaleX +
              eyeJx * 1.5 * Math.max(0.55, anchors.eyeGazeScaleX);
            const gazeY =
              -lookY * pupilScaleY * anchors.eyeGazeScaleY +
              eyeJy * 1.25 * Math.max(0.55, anchors.eyeGazeScaleY);
            const blinkScale = open > 1.02 ? 1 - (open - 1.02) * 0.24 : 1.0;
            const gazeForeshortenX = 1 - Math.abs(lookX) * 0.08;
            const gazeForeshortenY = 1 - Math.abs(lookY) * 0.06;
            const jellySquashX = 1 + eyeJx * 0.042 - eyeJy * 0.03;
            const jellySquashY = 1 - eyeJx * 0.03 + eyeJy * 0.046;
            x = boxCx + (x - boxCx) * blinkScale * gazeForeshortenX * jellySquashX + gazeX;
            y = boxCy + (y - boxCy) * blinkScale * gazeForeshortenY * jellySquashY + gazeY;
            this.applyHeadTransformInPlace(x, y, 0.74, 0.69, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_HIGHLIGHT_MAIN: {
            const eg = eyeGaze!;
            const open = isLeftPart ? openL : openR;
            const gazeX =
              lookX * eg.highlightMainX * anchors.eyeGazeScaleX +
              eyeJx * 3.6 * Math.max(0.55, anchors.eyeGazeScaleX);
            const gazeY =
              -lookY * eg.highlightMainY * anchors.eyeGazeScaleY +
              eyeJy * 3.0 * Math.max(0.55, anchors.eyeGazeScaleY);
            const blinkSquishY = 0.68 + Math.min(1, open) * 0.32;
            const blinkSpreadX = 1 + (1 - Math.min(1, open)) * 0.18;
            x = boxCx + (x - boxCx) * blinkSpreadX + gazeX;
            y = boxCy + (y - boxCy) * blinkSquishY + gazeY;
            this.applyHeadTransformInPlace(x, y, 0.76, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_HIGHLIGHT_SUB: {
            const eg = eyeGaze!;
            x +=
              lookX * eg.highlightSubX * anchors.eyeGazeScaleX -
              eyeJx * 1.8 * Math.max(0.55, anchors.eyeGazeScaleX);
            y +=
              -lookY * eg.highlightSubY * anchors.eyeGazeScaleY +
              eyeJy * 2.2 * Math.max(0.55, anchors.eyeGazeScaleY);
            this.applyHeadTransformInPlace(x, y, 0.75, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_STARRY: {
            // Partial starry values show a smaller opaque star rather than a faded one.
            const gazeX =
              lookX * starTx * anchors.eyeGazeScaleX +
              eyeJx * 3.0 * Math.max(0.55, anchors.eyeGazeScaleX);
            const gazeY =
              -lookY * starTy * anchors.eyeGazeScaleY +
              eyeJy * 2.6 * Math.max(0.55, anchors.eyeGazeScaleY);
            x = boxCx + (x - boxCx) * partTwinkle;
            y = boxCy + (y - boxCy) * partTwinkle;
            this.rotate2DCosSinInPlace(x, y, boxCx, boxCy, partRotCos, partRotSin);
            x = this.tmpX + gazeX;
            y = this.tmpY + gazeY;
            this.applyHeadTransformInPlace(x, y, 0.76, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_LASHES_UPPER: {
            const open = isLeftPart ? openL : openR;
            const smile = isLeftPart ? smileL : smileR;
            const closeAmt = Math.max(0, 1 - open);
            const wideAmt = Math.max(0, open - 1);
            const lid0 = this.fLashBend ? this.lidYAt(isLeftPart, x) : NaN;
            if (lid0 === lid0) {
              // Ride the eye white's top edge as EYE_SCLERA squashes it, column by column, so
              // the lash's arc flattens into the shut lid; the band thins as it closes, and the
              // strands hanging below the lid shorten most.
              const sc = eyeScleraBounds!;
              const eyeCy = this.shutLineY(isLeftPart, x, open);
              const lidScaleY = 0.05 + Math.max(0.04, open) * 0.95;
              // Past the white's corners the lid's motion dies out slowly, so neither the strands
              // toward the nose nor the outer wing break off the shut lid at an angle.
              const inner = (x - (sc.x + sc.w / 2)) * eyeLidInnerSide > 0;
              const shut = this.layout.projectLids ? smoothstep01(0.5, 1, closeAmt) : 0;
              const follow = !this.layout.projectLids
                ? Math.max(0, 1 - this.lidOutside(isLeftPart, x) / 10)
                : inner
                  ? 1 - smoothstep01(0, 34, this.lidOutside(isLeftPart, x))
                  : open > 1
                    ? Math.max(0, 1 - this.lidOutside(isLeftPart, x) / 10)
                    : 1 - smoothstep01(0, 44, this.lidOutside(isLeftPart, x));
              // Shut, the strands fanned out at both corners fold into the one line of the lid.
              const reach = follow + (1 - follow) * shut;
              const c = Math.min(1, closeAmt) * reach;
              // It tapers from well inside the corner, or the band would end in a step there.
              const fold =
                shut * (y < lid0 ? smoothstep01(0.7, 1.6, this.lidAcross(isLeftPart, x)) : 1);
              const open0 =
                (y < lid0 ? 1 - 0.4 * c : 1 - 0.62 * c) *
                (1 - 0.45 * shut * this.lidAway(isLeftPart));
              const thin = open0 + (0.05 - open0) * fold;
              // Near shut, reach on down over what is left of the white, so none shows under it.
              const whiteLeft = (this.lidYAt(isLeftPart, x, true) - lid0) * lidScaleY;
              const cover = whiteLeft * smoothstep01(0.6, 1, c);
              const lifted =
                lid0 + ((lid0 - eyeCy) * (lidScaleY - 1) + cover) * reach + (y - lid0) * thin;
              y =
                lid.fold > 0
                  ? lid.upperY(sc, x, y, this.lidAcross(isLeftPart, x), eyeCy, lifted)
                  : lifted;
            } else {
              const dropCurve = evalBezierPath1D(u, 0.55, 1.12, 1.12, 0.55);
              y +=
                (closeAmt * 18.0 * dropCurve - wideAmt * 4.5 * dropCurve) * anchors.eyeBlinkScale;
            }
            if (smile > 0.01) {
              const smileArc = evalBezierPath1D(u, 0.15, -0.45, -0.45, 0.15);
              y += smile * 3.2 * smileArc;
            }
            const wingWeight = isLeftPart ? Math.pow(u, 2.2) : Math.pow(1 - u, 2.2);
            // The outer wing flicks with the lash-wiggle physics, scaled by render.lashWiggle
            // (0 keeps painted lashes still; 1 when unset).
            const lashWiggle = p.ParamLashWiggle * (this.renderConfig.lashWiggle ?? 1);
            y += lashWiggle * 3.0 * wingWeight;
            x += lashWiggle * 1.1 * wingWeight * (isLeftPart ? 1 : -1);
            this.applyHeadTransformInPlace(x, y, 0.73, 0.69, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_LASHES_LOWER: {
            const smile = isLeftPart ? smileL : smileR;
            const arch = evalBezierPath1D(u, 0.1, 1.0, 1.0, 0.1);
            const bot0 = this.fLashBend ? this.lidYAt(isLeftPart, x, true) : NaN;
            if (bot0 === bot0) {
              // Move with the eye white's bottom edge exactly as EYE_SCLERA squashes and lifts
              // it, so no band of skin opens between the white and the lower lid when the eye
              // narrows or smiles.
              const open = isLeftPart ? openL : openR;
              const sc = eyeScleraBounds!;
              const eyeCy = this.shutLineY(isLeftPart, x, open);
              const lidScaleY = 0.05 + Math.max(0.04, open) * 0.95;
              let dy = (bot0 - eyeCy) * (lidScaleY - 1);
              const vs = (bot0 - sc.y) / sc.h;
              if (smile > 0.01 && vs > 0.5) {
                const us = Math.max(0, Math.min(1, (x - sc.x) / sc.w));
                const room = lid.lowerLift;
                dy -=
                  smile * 4.2 * evalBezierPath1D(us, 0, 1.0, 1.0, 0) * ((vs - 0.5) / 0.5) * room;
              }
              const reach = Math.max(0, 1 - this.lidOutside(isLeftPart, x) / 10);
              y += dy * reach - smile * 4.2 * arch * (1 - reach);
            } else {
              y -= smile * 4.2 * arch;
            }
            this.applyHeadTransformInPlace(x, y, 0.72, 0.68, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_CREASE: {
            const open = isLeftPart ? openL : openR;
            const smile = isLeftPart ? smileL : smileR;
            const closeAmt = Math.max(0, 1 - open);
            const wideAmt = Math.max(0, open - 1);
            const curve = evalBezierPath1D(u, 0.5, 1.08, 1.08, 0.5);
            y +=
              (closeAmt * 11.0 * curve - wideAmt * 5.0 * curve) * anchors.eyeBlinkScale -
              smile * 1.8 * curve;
            this.applyHeadTransformInPlace(x, y, 0.74, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_CLOSED: {
            const smile = isLeftPart ? smileL : smileR;
            const arch = evalBezierPath1D(u, 0.1, 1.1, 1.1, 0.1);
            y += (0.55 - smile) * 6.0 * arch;
            this.applyHeadTransformInPlace(x, y, 0.73, 0.69, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.EYE_GENERIC: {
            const open = isLeftPart ? openL : openR;
            const lidScaleY = 0.25 + Math.max(0.05, open) * 0.75;
            y = boxCy + (y - boxCy) * lidScaleY;
            this.applyHeadTransformInPlace(x, y, 0.73, 0.69, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.BROW: {
            const browY = isLeftPart ? p.ParamBrowLY : p.ParamBrowRY;
            const browForm = isLeftPart ? p.ParamBrowLForm : p.ParamBrowRForm;
            const archCurve = evalBezierPath1D(u, -0.3, 1.0, 1.0, -0.3);
            y -= browForm * 3.8 * archCurve;
            this.rotate2DCosSinInPlace(x, y, boxCx, boxCy, partRotCos, partRotSin);
            x = this.tmpX;
            y = this.tmpY - browY * 10.5;
            this.applyHeadTransformInPlace(x, y, 0.76, 0.74, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MOUTH_CLOSED: {
            this.skull.restY = by0;
            if (seam) {
              this.lips.place(seam, true, x, y, u, v, this.xy);
              this.applyHeadTransformInPlace(this.xy[0], this.xy[1], 0.76, 0.7, 0.05, true);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            const px1 = this.mouthProfile.pxScale;
            const cornerCurve = evalBezierPath1D(u, 1.0, -0.15, -0.15, 1.0);
            const widthFactor = Math.max(
              0.45,
              0.92 + mouthForm * 0.22 - mouthPucker * 0.36 + fine.weigh(-0.14, -0.1, 0.06, 0)
            );
            x = boxCx + (x - boxCx) * widthFactor + this.fMouthShiftX;
            // Pressed lips thin the line and take most of the smile out of it.
            if (fine.press > 0) y = boxCy + (y - boxCy) * fine.pressed(0.42);
            y -= mouthForm * (5.0 * px1) * cornerCurve * fine.pressed(0.35);
            // Pursed lips: a closed pucker presses the corners down, so the short line flattens
            // into a small pout instead of reading as a shrunken smile.
            if (mouthPucker > 0) {
              y += mouthPucker * (CLOSED_PUCKER_CORNER_DROP_PX * px1) * cornerCurve;
            }
            y -= mouthX * (u - 0.5) * (6.0 * px1);
            // A shrug arches the middle of the line up; a lifted or dropped lip takes its edge along.
            if (fine.shrug > 0)
              y -= fine.shrug * (4.4 * px1) * evalBezierPath1D(u, -0.35, 1.0, 1.0, -0.35);
            if (fine.upperUp > 0 || fine.lowerDown > 0)
              y += fine.lipShiftY(v, 0, 1.8 * px1, 1.8 * px1);
            this.applyHeadTransformInPlace(x, y, 0.76, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MOUTH_POUT:
          case Role.MOUTH_CAVITY: {
            if (role === Role.MOUTH_CAVITY && seam) {
              this.lips.place(seam, false, x, y, u, v, this.xy);
              this.applyHeadTransformInPlace(this.xy[0], this.xy[1], 0.76, 0.7, 0.05, true);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            if (line && lineGuard > 0) {
              x = line.plain[i] + lineWeight * (dst[i] - line.plain[i]);
              y = line.plain[i + 1] + lineWeight * (dst[i + 1] - line.plain[i + 1]);
            } else {
              this.mouthShapeInPlace(role, b, x, y, u, v);
              if (line) this.keepMouthLineInPlace(line.distances, i, role, b, x, y);
              x = this.tmpX;
              y = this.tmpY;
            }
            // An old rig's tongue inside the cavity stretches out with it when there is no tongue-out layer.
            if (role === Role.MOUTH_CAVITY && part.cavityTongue && this.tongue.stretch > 0) {
              this.tongue.stretchInto(x, y, v, b, this.fMouthShiftX, mouthX, this.xy);
              x = this.xy[0];
              y = this.xy[1];
            }
            const pout = role === Role.MOUTH_POUT;
            this.applyHeadTransformInPlace(x, y, pout ? 0.77 : 0.76, pout ? 0.71 : 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MOUTH_TEETH: {
            const px1 = this.mouthProfile.pxScale;
            const topY = b.y + b.h * this.fTeethHingeV;
            const teethScaleY =
              (0.55 + mouthOpen * 0.45 + fine.upperUp * 0.18) * fine.pressed(0.26);
            x =
              boxCx +
              (x - boxCx) * Math.max(0.55, this.fMouthScaleX * 0.94) +
              this.fMouthShiftX * 0.96;
            y =
              topY +
              (y - topY) * teethScaleY -
              mouthForm * 1.5 * px1 -
              mouthX * (u - 0.5) * 3.6 * px1 -
              fine.weigh(0, 2.2 * px1, 2.2 * px1, 0);
            this.applyHeadTransformInPlace(x, y, 0.76, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MOUTH_TONGUE: {
            this.tongue.deformInnerInto(
              x,
              y,
              u,
              v,
              b,
              this.fMouthScaleX,
              this.fMouthShiftX,
              mouthOpen,
              mouthPucker,
              mouthX,
              this.xy
            );
            this.applyHeadTransformInPlace(this.xy[0], this.xy[1], 0.76, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MOUTH_TONGUE_OUT: {
            this.tongue.deformOutLayerInto(
              x,
              y,
              u,
              v,
              b,
              this.fMouthScaleX,
              this.fMouthShiftX,
              mouthX,
              this.xy
            );
            this.applyHeadTransformInPlace(this.xy[0], this.xy[1], 0.77, 0.71, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.MOUTH_GENERIC: {
            const px1 = this.mouthProfile.pxScale;
            const genericScaleY =
              (0.4 + mouthOpen * 0.65 + fine.weigh(0, 0, 0.1, 0.12)) * fine.pressed(0.3);
            x = boxCx + (x - boxCx) * Math.max(0.5, this.fMouthScaleX) + this.fMouthShiftX;
            y =
              boxCy +
              (y - boxCy) * genericScaleY +
              fine.lipShiftY(v, 2.4 * px1, 1.4 * px1, 1.6 * px1);
            this.applyHeadTransformInPlace(x, y, 0.76, 0.7, 0.05, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.HAIR_SIDE: {
            if (tuftFrame) {
              const flex = evalCantileverFlexInto(
                bx0,
                by0,
                tuftFrame.rootX,
                tuftFrame.rootY,
                tuftFrame.axisX,
                tuftFrame.axisY,
                tuftFrame.axialSpan,
                TUFT_DEAD_ZONE,
                this.flexScratch
              );
              const theta = evalTuftTorque(
                tuftFrame.axisX,
                tuftFrame.axisY,
                flex.wMid,
                flex.wTip,
                0.1 * p.ParamHairSide1,
                0.14 * p.ParamHairSide2,
                0.08 * p.ParamCatEarBounce + 0.02 * (breath - 0.5)
              );
              this.rotate2DInPlace(x, y, tuftFrame.rootX, tuftFrame.rootY, theta);
              this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0, 0, 0);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            if (this.renderConfig.frontHairUnified) {
              this.frontHairInPlace(
                x,
                y,
                bx0,
                by0,
                anchors,
                p,
                strandGroupX(part.meta.strandGroup, b),
                part.meta.group === 'accessory' ? [b.x + b.w / 2, b.y + b.h / 2] : undefined,
                part.meta.id
              );
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            // Sub-segments (_mid / _tip) share parent hair_side_L/R root & continuous gv -> zero seam!
            const gv = Math.max(0, Math.min(1, (by0 - sideParentTopY) / sideParentH));
            const midW = Math.sin(gv * Math.PI * 0.85);
            const tipW = Math.pow(gv, 1.75);
            const asym = (isLeftPart ? 1.05 : 0.95) * (1 + strandLag * 0.35);
            const swayX = (p.ParamHairSide1 * 15 * midW + p.ParamHairSide2 * 30 * tipW) * asym;
            const liftY = -Math.abs(p.ParamHairSide2) * 6.0 * tipW;
            const free = this.skull.active ? this.skull.strandWeight(bx0, by0) : 1;
            x += swayX * free;
            y += liftY * free;
            this.rotate2DInPlace(
              x,
              y,
              sideParentRootX,
              sideParentRootY,
              -p.ParamHairSide1 * 0.05 * free
            );
            this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0, 0, 0);
            this.relaxHairInPlace(by0, bx0);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.HAIR_BANGS: {
            if (tuftFrame) {
              const flex = evalCantileverFlexInto(
                bx0,
                by0,
                tuftFrame.rootX,
                tuftFrame.rootY,
                tuftFrame.axisX,
                tuftFrame.axisY,
                tuftFrame.axialSpan,
                TUFT_DEAD_ZONE,
                this.flexScratch
              );
              const theta = evalTuftTorque(
                tuftFrame.axisX,
                tuftFrame.axisY,
                flex.wMid,
                flex.wTip,
                0.11 * p.ParamHairFront,
                0.15 * (0.55 * p.ParamHairSide2 + 0.45 * p.ParamHairFront),
                0.08 * p.ParamCatEarBounce + 0.02 * (breath - 0.5)
              );
              this.rotate2DInPlace(x, y, tuftFrame.rootX, tuftFrame.rootY, theta);
              this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0, 0, 0);
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            if (this.renderConfig.frontHairUnified) {
              this.frontHairInPlace(
                x,
                y,
                bx0,
                by0,
                anchors,
                p,
                strandGroupX(part.meta.strandGroup, b),
                part.meta.group === 'accessory' ? [b.x + b.w / 2, b.y + b.h / 2] : undefined,
                part.meta.id
              );
              x = this.tmpX;
              y = this.tmpY;
              break;
            }
            const gv = anchors.hasBangsBounds
              ? Math.max(0, Math.min(1, (by0 - anchors.bangsTopY) / anchors.bangsH))
              : v;
            const tipW = Math.pow(Math.max(0, (gv - 0.18) / 0.82), 1.65);
            const phaseScale = 1 + strandLag * 0.4;
            const free = this.skull.active ? this.skull.strandWeight(bx0, by0) : 1;
            x += p.ParamHairFront * 15 * tipW * phaseScale * free;
            y -= Math.abs(p.ParamHairFront) * 2.8 * tipW * free;
            this.applyHeadTransformInPlace(x, y, 0, 0, 0);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.AHOGE: {
            const tipFlex = 1 - v;
            y = rootY + (y - rootY) * (1 + p.ParamCatEarBounce * 0.085);
            x += p.ParamAhoge * 11 * tipFlex * tipFlex;
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0.72, 0.88, 0.04);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.PROP_HEAD: {
            // Head-mounted props (e.g. defensive-coding iron basin helmet) follow head tilt & bounce cleanly
            y -= p.ParamCatEarBounce * 5.2;
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            this.applyHeadTransformInPlace(this.tmpX, this.tmpY, 0.92, 0.94, 0.06);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.PROP_HAND: {
            if (!skipPropHandDeform) {
              // Held props follow shared hand-slot pivot, arm sway, ribbon sway, and breathing bob
              this.rotate2DCosSinInPlace(x, y, propRootX, propRootY, partRotCos, partRotSin);
              this.evalBodyPointInPlace(
                this.tmpX + partSway + partArmSwing * 10,
                this.tmpY + partBob - Math.abs(partArmSwing) * 4,
                1.0,
                true
              );
              x = this.tmpX;
              y = this.tmpY;
            }
            break;
          }
          case Role.PROP_FLOAT: {
            // Floating meme badges & plushie (Server Busy, DeepThink, Blue Whale plushie)
            this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
            x = this.tmpX + partSway + this.fAx * 0.26;
            y = this.tmpY + partBob + this.fAy * 0.16;
            break;
          }
          case Role.PENDANT: {
            // Gravity-plumb hanging part:
            // - un-gripped / pendulum-gripped: follow head at pivot with zero head roll + dynamic swing
            // - rigid-gripped (1-point): rigid plumb translation with zero pendulum swing
            // - blend-gripped / 2-point fallback: follow head transform cleanly without pendulum swing
            //   so the pivot tracks the grip path instead of tearing from rest space
            if (pendantPlumb) {
              if (pendantGripMode !== 'rigid' && this.fPendantSwing !== 0) {
                this.rotate2DCosSinInPlace(x, y, rootX, rootY, partRotCos, partRotSin);
                x = this.tmpX;
                y = this.tmpY;
              }
              x += pendantRootDx;
              y += pendantRootDy;
            } else {
              this.applyHeadTransformInPlace(x, y, 0.35, 0.35, 0.04);
              x = this.tmpX;
              y = this.tmpY;
            }
            break;
          }
          case Role.FALLBACK_HEAD: {
            this.applyHeadTransformInPlace(x, y, 0.35, 0.35, 0.05);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
          case Role.FALLBACK_BODY:
          default: {
            this.evalBodyPointInPlace(x, y, 1.0, true);
            x = this.tmpX;
            y = this.tmpY;
            break;
          }
        }

        if (fittedPanel && by0 <= fittings.buckle[1] + 2.92 * this.poseSpan) {
          this.warpOut[0] = x;
          this.warpOut[1] = y;
          this.bodice.attach(bx0, by0, this.warpOut, role === Role.BODY_INNER, carriesPlush);
          x = this.warpOut[0];
          y = this.warpOut[1];
        }
        if (neckJoin && (role !== Role.FACE_EXTRA || overlayDrop !== 0)) {
          const jx = neckJoin[0];
          const jy = neckJoin[1];
          const d = Math.hypot((bx0 - jx) * 0.76, by0 - jy) / this.poseSpan;
          if (d < 1.22) {
            // Same projected patch on both sides of an illustrated jaw/neck seam.
            const t = Math.min(1, Math.max(0, (1.22 - d) / 0.88));
            const w = t * t * (3 - 2 * t);
            const gain = Math.min(
              1,
              6 * (Math.abs(this.fAx) + Math.abs(this.fAy) + Math.abs(this.fAzRad))
            );
            const blend = w * gain;
            if (role === Role.FACE_EXTRA) {
              // Keep the painted overlay on its original head pose. Only the
              // jaw displacement inherits the seam's 32% body contribution.
              this.applyHeadTransformInPlace(bx0, by0, 0.45, 0.38, 0.05);
              const headDX = x - this.tmpX;
              const headDY = y - this.tmpY;
              this.evalBodyPointInPlace(bx0, by0, 1, true);
              const bodyX = this.tmpX;
              const bodyY = this.tmpY;
              this.evalBodyPointInPlace(bx0, by0 + overlayDrop, 1, true);
              x += (this.tmpX - bodyX - headDX) * 0.32 * blend;
              y += (this.tmpY - bodyY - headDY) * 0.32 * blend;
            } else {
              const seamY = by0 + this.jawDeltaY(bx0, by0, faceBaseBounds);
              this.skull.project(bx0, seamY, Role.FACE_BASE, false);
              const dx = this.skull.x - this.fHeadBase0X,
                dy = this.skull.y - this.fHeadBase0Y;
              const hx = this.fLiveHeadPivotX + dx * this.fCosHeadRoll - dy * this.fSinHeadRoll;
              const hy = this.fLiveHeadPivotY + dx * this.fSinHeadRoll + dy * this.fCosHeadRoll;
              this.evalBodyPointInPlace(bx0, seamY, 1, true);
              x += (hx * 0.68 + this.tmpX * 0.32 - x) * blend;
              y += (hy * 0.68 + this.tmpY * 0.32 - y) * blend;
            }
            if (role === Role.BODY_INNER) {
              // Carry the hidden neck edge under the jaw at either pitch extreme.
              y -= blend * this.poseSpan * (0.095 * Math.abs(this.fAy) + 0.03 * Math.abs(this.fAx));
            }
          }
        }

        if (h9ChainActive) {
          // The part's own deformer already carries every ancestor (nested).
          // Local position = rest + the vertex's own motion before the head transform.
          const lx = this.h9LocalSet ? bx0 + this.h9LocalX - h9StartX : bx0;
          const ly = this.h9LocalSet ? by0 + this.h9LocalY - h9StartY : by0;
          mapHead9AxisPointInto(this.head9AxisStates, h9Chain![0], lx, ly, this.h9MapOut);
          const h9dx = this.h9MapOut[0] - lx;
          const h9dy = this.h9MapOut[1] - ly;
          // The deformers work in the unrolled head's frame; the offset rolls with the head.
          const cosRoll = this.fCosHeadRoll;
          const sinRoll = this.fSinHeadRoll;
          x += cosRoll * h9dx - sinRoll * h9dy;
          y += sinRoll * h9dx + cosRoll * h9dy;
        }
        if (this.bodyShift.active) {
          // Things floating beside her follow the body only part of the way.
          this.bodyShift.project(x, y, this.xy, role === Role.PROP_FLOAT ? 0.45 : 1);
          x = this.xy[0];
          y = this.xy[1];
        }
        dst[i] = x;
        dst[i + 1] = y;
      }
    } finally {
      if (headAnchor || catEarAnchor) this.skull.clearAnchor();
    }
    if (dst !== part.deformedPositions) return;

    if (part.blendOpacity) {
      for (const b of part.blendOpacity) {
        opacity += evalBlendScalar(
          b.keys,
          b.values,
          (p as unknown as Record<string, number>)[b.param]
        );
      }
      opacity = opacity < 0 ? 0 : opacity > 1 ? 1 : opacity;
    }
    part.liveOpacity = opacity;
    part.liveLedGlow = ledGlow;
    part.liveCheekBlush = cheekBlush;
    part.liveSparkleBoost = sparkleBoost;
    part.needsDeform = false;
    part.bufferDirty = true;
    part.lastMetaOpacity = part.meta.opacity;
  }

  /** One mask target shared by the eye clips and successive cast shadows. */
  private beginMask(w: number, h: number): void {
    const gl = this.gl;
    if (!this.clipFbo || !this.clipTex || this.clipW !== w || this.clipH !== h) {
      if (!this.clipTex) this.clipTex = gl.createTexture();
      if (!this.clipFbo) this.clipFbo = gl.createFramebuffer();
      gl.activeTexture(gl.TEXTURE1);
      this.cachedTexUnit = 1;
      gl.bindTexture(gl.TEXTURE_2D, this.clipTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.clipFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.clipTex, 0);
      this.clipW = w;
      this.clipH = h;
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.clipFbo);
    }
    this.setStencilTest(false);
    this.setColorMask(true);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  private bindMask(inverse = false): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.activeTexture(gl.TEXTURE1);
    this.cachedTexUnit = 1;
    gl.bindTexture(gl.TEXTURE_2D, this.clipTex);
    gl.uniform1i(this.uUseClip, inverse ? 2 : 1);
  }

  /** Unbinds the clip texture, so the next mask can be drawn into it. */
  private endClip(): void {
    const gl = this.gl;
    gl.uniform1i(this.uUseClip, 0);
    gl.activeTexture(gl.TEXTURE1);
    this.cachedTexUnit = 1;
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private setStencilTest(enabled: boolean): void {
    if (this.cachedStencilTest !== enabled) {
      if (enabled) this.gl.enable(this.gl.STENCIL_TEST);
      else this.gl.disable(this.gl.STENCIL_TEST);
      this.cachedStencilTest = enabled;
    }
  }

  private setColorMask(writeColor: boolean): void {
    if (this.cachedColorMask !== writeColor) {
      this.gl.colorMask(writeColor, writeColor, writeColor, writeColor);
      this.cachedColorMask = writeColor;
    }
  }

  private setBlend(enabled: boolean, src: number, dst: number): void {
    if (this.cachedBlendEnabled !== enabled) {
      if (enabled) this.gl.enable(this.gl.BLEND);
      else this.gl.disable(this.gl.BLEND);
      this.cachedBlendEnabled = enabled;
    }
    if (enabled && (this.cachedBlendSrc !== src || this.cachedBlendDst !== dst)) {
      this.gl.blendFunc(src, dst);
      this.cachedBlendSrc = src;
      this.cachedBlendDst = dst;
    }
  }

  private drawPartMesh(
    part: LoadedPart,
    opacity: number,
    ledGlow: number,
    cheekBlush: number,
    sparkleBoost: number,
    mode: DrawMode,
    offsetX = 0,
    offsetY = 0
  ): void {
    const gl = this.gl;

    if (mode === 0 && part.role === Role.FACE_BASE && this.skull.active && this.manifest) {
      const rt = getRendererRuntime(this);
      const { eyeLCenter: l, eyeRCenter: r } = this.manifest;
      const b = part.meta.bounds,
        unit = this.poseSpan;
      const axisX = b.w / unit;
      const axisY = b.h / unit;
      const axisZ = this.skull.eyeAngle;
      const originX = (b.x - (l[0] + r[0]) / 2) / unit;
      const originY = (b.y - (l[1] + r[1]) / 2) / unit;
      gl.uniform2f(
        this.uHeadAngles,
        Math.max(-1, Math.min(1, this.fTurnX)),
        Math.max(-1, Math.min(1, this.fTurnY))
      );
      if (
        !rt.faceUniformValid ||
        rt.faceAxisX !== axisX ||
        rt.faceAxisY !== axisY ||
        rt.faceAxisZ !== axisZ
      ) {
        gl.uniform3f(this.uFaceAxis, axisX, axisY, axisZ);
        rt.faceAxisX = axisX;
        rt.faceAxisY = axisY;
        rt.faceAxisZ = axisZ;
      }
      if (!rt.faceUniformValid || rt.faceOriginX !== originX || rt.faceOriginY !== originY) {
        gl.uniform2f(this.uFaceOrigin, originX, originY);
        rt.faceOriginX = originX;
        rt.faceOriginY = originY;
      }
      this.setNoseUniforms(this.manifest);
      const prof = this.skull.profile;
      if (prof) {
        if (this.faceEdgeProfile !== prof) {
          for (let i = 0; i < 24; i++) {
            this.skull.evalEdgesAt(prof.top + ((prof.bot - prof.top) * i) / 23);
            this.faceEdgeData[i * 2] = this.skull.edgeL;
            this.faceEdgeData[i * 2 + 1] = this.skull.edgeR;
          }
          this.faceEdgeProfile = prof;
          rt.faceEdgeUploadedProfile = null;
        }
        if (rt.faceEdgeUploadedProfile !== prof) {
          gl.uniform2fv(this.uFaceEdge, this.faceEdgeData);
          rt.faceEdgeUploadedProfile = prof;
        }
        if (
          !rt.faceUniformValid ||
          rt.faceRowsMode !== 1 ||
          rt.faceRowsTop !== prof.top ||
          rt.faceRowsBot !== prof.bot
        ) {
          gl.uniform3f(this.uFaceRows, prof.top, prof.bot, 1);
          rt.faceRowsTop = prof.top;
          rt.faceRowsBot = prof.bot;
          rt.faceRowsMode = 1;
        }
      } else if (!rt.faceUniformValid || rt.faceRowsMode !== 0) {
        gl.uniform3f(this.uFaceRows, 0, 1, 0);
        rt.faceRowsTop = 0;
        rt.faceRowsBot = 1;
        rt.faceRowsMode = 0;
      }
      rt.faceUniformValid = true;
      this.facePass = true;
    } else if (this.facePass) {
      gl.uniform2f(this.uHeadAngles, 0, 0);
      this.facePass = false;
    }
    if (part.bufferDirty) {
      if (this.cachedArrayBuffer !== part.vertexBuffer) {
        gl.bindBuffer(gl.ARRAY_BUFFER, part.vertexBuffer);
        this.cachedArrayBuffer = part.vertexBuffer;
      }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, part.deformedPositions);
      part.bufferDirty = false;
    }

    const targetVao = mode === 1 ? part.wireVao : part.vao;
    if (this.cachedVao !== targetVao) {
      gl.bindVertexArray(targetVao);
      this.cachedVao = targetVao;
    }

    if (this.cachedTexUnit !== 0) {
      gl.activeTexture(gl.TEXTURE0);
      this.cachedTexUnit = 0;
    }
    if (this.cachedBoundTexture !== part.texture) {
      gl.bindTexture(gl.TEXTURE_2D, part.texture);
      this.cachedBoundTexture = part.texture;
      this.sampling.use(gl, part.sampling);
    }
    if (!this.cachedTexUniformBound) {
      gl.uniform1i(this.uTex, 0);
      this.cachedTexUniformBound = true;
    }

    if (this.cachedOffsetX !== offsetX || this.cachedOffsetY !== offsetY) {
      gl.uniform2f(this.uOffsetPx, offsetX, offsetY);
      this.cachedOffsetX = offsetX;
      this.cachedOffsetY = offsetY;
    }
    if (this.cachedOpacity !== opacity) {
      gl.uniform1f(this.uOpacity, opacity);
      this.cachedOpacity = opacity;
    }
    const cutoff =
      (mode === 2 || mode === 4) && part.role === Role.MOUTH_CAVITY
        ? this.layout.cavityCutoff
        : 0.32;
    if (this.cachedAlphaCutoff !== cutoff) {
      gl.uniform1f(this.uAlphaCutoff, cutoff);
      this.cachedAlphaCutoff = cutoff;
    }
    if (this.cachedLedGlow !== ledGlow) {
      gl.uniform1f(this.uLedGlow, ledGlow);
      this.cachedLedGlow = ledGlow;
    }
    if (this.cachedCheekBlush !== cheekBlush) {
      gl.uniform1f(this.uCheekBlush, cheekBlush);
      this.cachedCheekBlush = cheekBlush;
    }
    if (this.cachedSparkleBoost !== sparkleBoost) {
      gl.uniform1f(this.uSparkleBoost, sparkleBoost);
      this.cachedSparkleBoost = sparkleBoost;
    }
    const seam = this.renderConfig.lipSeam;
    if (seam && mode === 0 && (part.meta.id === seam.lip || part.meta.id === seam.cavity)) {
      const border = part.meta.id === seam.lip;
      mode = border ? 9 : 8;
      this.lips.use(gl, seam, border);
    }
    if (this.cachedMode !== mode) {
      gl.uniform1i(this.uMode, mode);
      this.cachedMode = mode;
    }
    const globe = this.renderConfig.backHairGlobe;
    const cord = this.renderConfig.cordBridge;
    this.cordMaterial.layer(gl, part.meta.bounds, cord?.part === part.meta.id ? cord : undefined);
    this.hairMaterial.layer(
      gl,
      part.meta.bounds,
      globe?.finish?.[part.meta.id],
      this.napeActive && part.meta.globeLayer && part.meta.globeLayer !== 'line'
        ? globe?.nape
        : undefined
    );
    const lid = part.sideSign >= 0 ? this.lidL : this.lidR;
    const shade =
      lid.shade > 0 && (part.role === Role.EYE_SCLERA || followsGaze(part.role)) ? lid.shade : 0;
    if (this.lidShade !== shade) {
      gl.uniform1f(this.uLidShade, shade);
      this.lidShade = shade;
    }
    let feather = false;
    if (lid.taper > 0 && part.role === Role.EYE_LASHES_UPPER) {
      const left = part.sideSign >= 0;
      const eye = this.lidEdges(left)?.part.meta.bounds;
      if (eye) {
        // The fine inner tips would otherwise become long hairlines once the lash is flat.
        const b = part.meta.bounds;
        const side = this.lidInnerSide(left);
        const start = eye.x + eye.w * (0.5 + side * 0.394);
        const scale = side / (eye.w * 0.22);
        const low = (eye.y - b.y + eye.h * 0.135) / b.h;
        gl.uniform4f(this.uLashFold, scale * b.w, scale * (b.x - start), low, lid.taper);
        feather = true;
      }
    }
    if (!feather && this.lashFoldActive) gl.uniform4f(this.uLashFold, 0, 0, 0, 0);
    this.lashFoldActive = feather;
    let vClipX = -1;
    let vClipY = 0;
    if (mode === 0 && part.role === Role.MOUTH_TONGUE_OUT) {
      this.tongue.outLayerCutInto(part.meta.bounds.h, this.vClipScratch);
      vClipX = this.vClipScratch[0];
      vClipY = this.vClipScratch[1];
    }
    if (this.cachedVClipX !== vClipX || this.cachedVClipY !== vClipY) {
      gl.uniform2f(this.uVClip, vClipX, vClipY);
      this.cachedVClipX = vClipX;
      this.cachedVClipY = vClipY;
    }

    const count = this.cullEmpty && mode !== 5 ? part.paintedCount : part.indexCount;
    const offset = count === part.indexCount ? 0 : part.triangles.byteLength;
    if (mode === 1) {
      gl.drawElements(gl.LINES, part.wireIndexCount, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, offset);
      if (mode === 0 && this.hairMaterial.under(gl)) {
        const src = this.cachedBlendSrc,
          dst = this.cachedBlendDst;
        this.setBlend(true, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
        gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, offset);
        this.setBlend(true, src, dst);
      }
    }
  }

  public getManifest(): RigManifest | null {
    return this.manifest;
  }

  public render(
    params: ParamValues,
    options: RenderOptions,
    sizeOverride?: { width: number; height: number }
  ): void {
    if (this.contextLost) return;
    const gl = this.gl;
    const manifest = this.manifest;
    const anchors = this.anchors;
    if (!manifest || !anchors || this.parts.length === 0) return;

    this.sampling.resize(this.canvas, this.renderConfig.sampling, sizeOverride);
    const displayW = gl.drawingBufferWidth,
      displayH = gl.drawingBufferHeight;
    if (!displayW || !displayH) return;
    this.cullEmpty =
      options.zoom * Math.min(displayW / manifest.canvasWidth, displayH / manifest.canvasHeight) >=
      0.66;

    this.setStencilTest(false);
    this.setColorMask(true);
    gl.viewport(0, 0, displayW, displayH);
    gl.clearStencil(0);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    if (this.cachedProgram !== this.program) {
      gl.useProgram(this.program);
      this.cachedProgram = this.program;
      this.cachedTexUniformBound = false;
      gl.uniform1i(this.uClipMask, 1);
      gl.uniform1i(this.uUseClip, 0);
    }

    if (
      this.cachedCanvasW !== manifest.canvasWidth ||
      this.cachedCanvasH !== manifest.canvasHeight
    ) {
      gl.uniform2f(this.uCanvasSize, manifest.canvasWidth, manifest.canvasHeight);
      this.cachedCanvasW = manifest.canvasWidth;
      this.cachedCanvasH = manifest.canvasHeight;
    }
    if (this.cachedViewportW !== displayW || this.cachedViewportH !== displayH) {
      gl.uniform2f(this.uViewportSize, displayW, displayH);
      this.cachedViewportW = displayW;
      this.cachedViewportH = displayH;
    }
    if (this.cachedZoom !== options.zoom) {
      gl.uniform1f(this.uZoom, options.zoom);
      this.cachedZoom = options.zoom;
    }
    if (this.cachedPanX !== options.panX || this.cachedPanY !== options.panY) {
      gl.uniform2f(this.uPan, options.panX, options.panY);
      this.cachedPanX = options.panX;
      this.cachedPanY = options.panY;
    }

    this.setBlend(true, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const timeSec = options.timeSec ?? performance.now() / 1000;
    const turnOn = headTurnOn(options.head9AxisEnabled, manifest.capabilities);
    const turnSwitched = turnOn !== this.lastTurnOn;
    this.lastTurnOn = turnOn;
    const frameChanged = this.shouldDeformFrame(params) || turnSwitched || this.head9AxisDirty;
    this.head9AxisDirty = false;

    let anyDirty = frameChanged;
    if (!anyDirty) {
      for (let i = 0; i < this.parts.length; i++) {
        const part = this.parts[i];
        if (part.meta.visible && part.needsDeform) {
          anyDirty = true;
          break;
        }
      }
    }

    // Glued parts are deformed together, so the seam is always computed from fresh positions.
    let glueDirty = false;
    if (this.glues.length) {
      glueDirty = frameChanged;
      for (const g of this.glues) {
        if (g.a.needsDeform || g.b.needsDeform || g.a.meta.grip || g.b.meta.grip) glueDirty = true;
      }
      if (glueDirty) anyDirty = true;
    }

    if (anyDirty) {
      this.prepareFrameKinematics(params, manifest, anchors, timeSec, turnOn);
      for (let i = 0; i < this.parts.length; i++) {
        const part = this.parts[i];
        if (!part.meta.visible || (this.deferredMouthParts && isMouthRole(part.role))) continue;
        if (frameChanged || part.needsDeform || part.meta.grip || (glueDirty && part.glued)) {
          this.deformPart(part, params, anchors);
          if (part.jawReference) this.guardJaw(part, params, anchors);
        }
      }
      if (this.deferredMouthParts) {
        let deformMouth = frameChanged;
        if (!deformMouth) {
          for (let i = 0; i < this.deferredMouthParts.length; i++) {
            const part = this.deferredMouthParts[i];
            if (
              part.meta.visible &&
              (part.needsDeform || part.meta.grip || (glueDirty && part.glued))
            ) {
              deformMouth = true;
              break;
            }
          }
        }
        if (deformMouth) {
          this.preparePout(params);
          for (let i = 0; i < this.deferredMouthParts.length; i++) {
            const part = this.deferredMouthParts[i];
            if (!part.meta.visible) continue;
            if (frameChanged || part.needsDeform || part.meta.grip || (glueDirty && part.glued)) {
              this.deformPart(part, params, anchors);
            }
          }
        }
      }
      this.applyGripBindings();
      if (glueDirty) this.applyGlue(params);
    }

    const layers = this.layers;
    const tongue = this.tongue.plan(
      layers.cavity,
      layers.tongue,
      layers.tongueOut,
      ownAlpha,
      liveAlpha
    );
    const tongueOverLip = tongue.overLipPass ? layers.cavity[tongue.overLipAfter] : null;

    const hr = manifest.headRange;
    const axNorm = hr ? (params.ParamAngleX / 30) * hr.x : params.ParamAngleX / 30;
    const ayNorm = hr ? (params.ParamAngleY / 30) * hr.y : params.ParamAngleY / 30;
    // The key light is fixed in the scene and the head turns under it. A caster standing d px
    // in front of a surface facing n throws its shadow d / (n . l) along the light, away from
    // it: turned away from the light the shadow lengthens and softens, turned toward it it
    // tucks in under the caster. Head angles as the arc-face turn draws them.
    const light = this.renderConfig.light;
    let castX = 0,
      castY = 0,
      castSoft = 1;
    if (light) {
      const yaw = axNorm * TURN_RAD + (params.ParamBodyAngleX * Math.PI) / 180;
      const pitch = ayNorm * 0.295 + (params.ParamBodyAngleY * Math.PI) / 180;
      const [lx, ly, lz] = light.dir;
      const ndl = Math.max(
        0.2,
        Math.sin(yaw) * Math.cos(pitch) * lx -
          Math.sin(pitch) * ly +
          Math.cos(yaw) * Math.cos(pitch) * lz
      );
      castSoft = lightReach(lz, ndl, light.maxReach);
      const scaled = light.maxReach !== undefined && ndl < lz;
      castX = scaled ? -lx * (castSoft / lz) : -lx / ndl;
      castY = scaled ? -ly * (castSoft / lz) : -ly / ndl;
    }
    const rt = getRendererRuntime(this);
    syncPartRefs(rt, this.parts, this.partMap, this.skull, this.lidL, this.lidR);
    rt.castX = castX;
    rt.castY = castY;
    this.napeActive = false;
    if (this.renderConfig.backHairGlobe?.nape && this.poseSpan) {
      const face = rt.pFaceBase;
      if (face?.grid) {
        this.napeActive = true;
        // Centre the local shadow between the moving jaw and the base of the skull.
        sampleGridInto(face.grid, this.fHeadBase0X, this.fHeadBase0Y, this.napePivot);
        const dx = this.poseSpan * 0.36 * this.fTurnX;
        this.hairMaterial.frame(
          gl,
          this.napePivot[0] - dx * this.fCosHeadRoll,
          this.napePivot[1] - dx * this.fSinHeadRoll,
          this.fCosHeadRoll / this.poseSpan,
          this.fSinHeadRoll / this.poseSpan
        );
      }
    }
    const fringe = this.fringeFrame.scan(layers.fringe, liveAlpha, isMainFringe);
    const fringeLast = fringe.overPassAfter >= 0 ? layers.fringe[fringe.overPassAfter] : null;
    let lastMask: LoadedPart | null = null;
    let clipBound = false;
    let clipInverse = false;

    for (const part of this.parts) {
      if (part.meta.maskOnly || !isDrawn(liveAlpha(part))) continue;

      // The tongue-out layer is cut along its own root line (u_vClip), never by a clip part.
      const clipBy = part.role === Role.MOUTH_TONGUE_OUT ? undefined : part.meta.clipBy;
      const inverse = part.meta.clipInvert === true;
      const maskPart = clipBy ? this.partMap.get(clipBy) : undefined;
      const visibleMask =
        maskPart && maskPart.meta.visible && maskPart.liveOpacity > CLIP_MASK_MIN_OPACITY;
      // Without a visible mask an inverse cutout covers the whole artwork.
      if (clipBy && (visibleMask || !inverse)) {
        if (visibleMask) {
          if (!this.skull.active) {
            if (clipBound) {
              this.endClip();
              clipBound = false;
            }
            this.setStencilTest(true);
            if (lastMask !== maskPart) {
              gl.clear(gl.STENCIL_BUFFER_BIT);
              this.setColorMask(false);
              gl.stencilFunc(gl.ALWAYS, 1, 0xff);
              gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
              this.drawPartMesh(maskPart, 1, 0, 0, 0, 2);
              this.setColorMask(true);
              lastMask = maskPart;
            }
            gl.stencilFunc(inverse ? gl.NOTEQUAL : gl.EQUAL, 1, 0xff);
            gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
            this.drawPartMesh(
              part,
              part.liveOpacity,
              part.liveLedGlow,
              part.liveCheekBlush,
              part.liveSparkleBoost,
              0
            );
            this.setStencilTest(false);
          } else {
            // The mask's coverage goes into a screen-sized texture and the clipped part is
            // multiplied by it, so it ends exactly as softly as the mask does (an iris at
            // the corner of the eye white has no stair steps along the cut).
            // The iris and its highlights share the same mask this frame.
            if (lastMask !== maskPart) {
              if (clipBound) {
                this.endClip();
                clipBound = false;
              }
              this.beginMask(displayW, displayH);
              this.drawPartMesh(maskPart, 1, 0, 0, 0, 4);
              lastMask = maskPart;
            }
            if (!clipBound || clipInverse !== inverse) {
              this.bindMask(inverse);
              clipBound = true;
              clipInverse = inverse;
            }
            // A collar-pinned neck's jaw shadow multiplies what it falls on, so it only
            // darkens the skin, and the collar when the chin dips onto it.
            // Parts that ask for it (blend: 'multiply') are drawn the same way.
            const multiply =
              (part.role === Role.NECK_SHADOW && this.fCollarPinned) ||
              part.meta.blend === 'multiply';
            if (multiply) this.setBlend(true, gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA);
            this.drawPartMesh(
              part,
              part.liveOpacity,
              part.liveLedGlow,
              part.liveCheekBlush,
              part.liveSparkleBoost,
              0
            );
            if (multiply) this.setBlend(true, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          }
        }
      } else {
        if (clipBound) {
          this.endClip();
          clipBound = false;
        }
        this.drawPartMesh(
          part,
          part.liveOpacity,
          part.liveLedGlow,
          part.liveCheekBlush,
          part.liveSparkleBoost,
          0
        );
      }

      // A rig with no tongue-out layer: once the last mouth layer is down, the stretched tongue
      // is drawn once more over the lower lip, as a stand-in shape in its own colour.
      if (part === tongueOverLip) {
        if (clipBound) {
          this.endClip();
          clipBound = false;
        }
        for (const inner of layers.tongue) {
          if (!inner.meta.visible) continue;
          const alpha = tongue.overLipAlpha(inner.meta.opacity, this.fOpenAlpha);
          if (isDrawn(alpha)) this.drawPartMesh(inner, alpha, 0, 0, 0, 5);
        }
      }

      // The hemisphere turns out from under the locks on the near side. Source-atop
      // masks the old seams on the inside without widening the silhouette.
      if (part === layers.backHairLast && this.renderConfig.backHairGlobe?.cover) {
        const back = layers.backHairDome;
        const strength = smoothstep01(0.006, 0.365, Math.abs(this.fTurnX));
        if (back && isDrawn(liveAlpha(back)) && strength > 0) {
          if (clipBound) {
            this.endClip();
            clipBound = false;
          }
          this.setBlend(true, gl.DST_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          this.hairMaterial.surface(gl, this.fTurnX);
          this.drawPartMesh(back, strength * back.liveOpacity, 0, 0, 0, 0);
          this.hairMaterial.surface(gl, 0);
          this.setBlend(true, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        }
      }
      // The head's shadow on the back hair: drawn right after the back hair and only inside
      // it, from the live face, side locks and bangs, so it moves with the front hair.
      const backShadow = this.renderConfig.backHairShadow;
      if (backShadow && part === layers.backHairLast && layers.backHairCasters.length) {
        if (clipBound) {
          this.endClip();
          clipBound = false;
        }
        const depth = light ? backShadow.depth : undefined;
        rt.backShadow = backShadow;
        lastMask = null;
        this.drawCastShadow(
          layers.backHairUnder,
          layers.backHairCasters,
          backShadow.alpha,
          depth ? backShadow.soft * castSoft : backShadow.soft,
          backShadow.color ?? BACK_HAIR_SHADOW_COLOR,
          rt.backShadowOffset
        );
      }

      // The head's shadow on the neck and collar, from the same light: drawn right after the
      // body and only on it, so the jaw and the side locks shade the neck as the head turns.
      const neckShadow = light ? this.renderConfig.neckShadow : undefined;
      if (neckShadow && part.role === Role.BODY_INNER && layers.backHairCasters.length) {
        if (clipBound) {
          this.endClip();
          clipBound = false;
        }
        rt.neckShadow = neckShadow;
        lastMask = null;
        this.drawCastShadow(
          [part],
          layers.backHairCasters,
          neckShadow.alpha,
          neckShadow.soft * castSoft,
          neckShadow.color ?? FRINGE_SHADOW_COLOR,
          rt.neckShadowOffset
        );
      }

      // The fringe casts only inside the face. For separated locks, accumulate
      // their associated coverage before tinting. Stamping the stencil on the
      // first nonzero sample would cut a bright seam into the overlap.
      if (part.role === Role.FACE_BASE && fringe.active) {
        if (clipBound) {
          this.endClip();
          clipBound = false;
        }
        const shadow = this.renderConfig.bangsShadow;
        const joined = shadow.singleLayer;
        lastMask = null;
        if (joined) {
          this.beginMask(displayW, displayH);
        } else {
          this.setStencilTest(true);
          gl.clear(gl.STENCIL_BUFFER_BIT);
          this.setColorMask(false);
          gl.stencilFunc(gl.ALWAYS, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          this.drawPartMesh(part, 1, 0, 0, 0, 2);
          this.setColorMask(true);
          gl.stencilFunc(gl.EQUAL, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        }
        const shadowColor = shadow.color ?? FRINGE_SHADOW_COLOR;
        gl.uniform3f(this.uShadowCol, shadowColor[0], shadowColor[1], shadowColor[2]);
        const reach = 1 + this.bodyShift.lean * 0.13;
        const lit = light && shadow.depth !== undefined;
        const shadowX = (lit ? castX * shadow.depth! : -axNorm * 4.5) * reach;
        const shadowY = (lit ? castY * shadow.depth! : shadow.offsetY) * reach;
        for (const caster of layers.fringe) {
          if (!drivesFringeEffects(liveAlpha(caster))) continue;
          if (fringe.mainCastsAlone && !isMainFringe(caster)) continue;
          // The light stays in scene space. The shift across the forehead
          // belongs to the lock, so it rolls and foreshortens with the skull.
          const inset = shadow.inset?.[caster.meta.id];
          const wrap = typeof inset === 'number' ? inset * Math.cos(this.fTurnX * TURN_RAD) : 0;
          this.drawPartMesh(
            caster,
            fringeShadowAlpha(joined ? 1 : shadow.alpha, caster.liveOpacity),
            0,
            0,
            0,
            joined ? 6 : 3,
            shadowX + wrap * this.fCosHeadRoll,
            shadowY + wrap * this.fSinHeadRoll
          );
        }
        if (joined) {
          this.bindMask();
          const radius =
            (shadow.soft ?? 0) *
            castSoft *
            options.zoom *
            Math.min(displayW / manifest.canvasWidth, displayH / manifest.canvasHeight);
          gl.uniform4f(this.uCast, 1 / displayW, 1 / displayH, 0, 0);
          gl.uniform2f(this.uCastStep, radius / displayW, radius / displayH);
          this.drawPartMesh(part, fringeShadowAlpha(shadow.alpha, part.liveOpacity), 0, 0, 0, 7);
          this.endClip();
        } else {
          this.setStencilTest(false);
        }
      }

      // Brows and lashes showing faintly through the fringe: once, after its last drawn layer.
      if (part === fringeLast) {
        if (clipBound) {
          this.endClip();
          clipBound = false;
        }
        const contact = this.renderConfig.headSolid?.headwear?.shape?.contact;
        if (
          light?.softCast &&
          contact &&
          contact.alpha > 0 &&
          layers.brim.length &&
          isDrawn(liveAlpha(layers.brim[0]))
        ) {
          rt.contactDepth = contact.depth;
          lastMask = null;
          this.drawSoftCast(
            layers.crown,
            layers.brim,
            contact.alpha,
            contact.soft * castSoft,
            this.renderConfig.backHairShadow?.color ?? BACK_HAIR_SHADOW_COLOR,
            rt.contactShadowOffset
          );
        }
        const through = this.renderConfig.sideHairThrough;
        lastMask = null;
        if (through !== undefined) {
          // Reuse the mask so tips show through wisps in proportion to their
          // coverage. Draw the fringe last just as in the color pass.
          this.beginMask(displayW, displayH);
          const angle = 1 - 0.58 * smoothstep01(0.26, 0.95, Math.abs(this.fTurnX));
          for (const strand of layers.backHairCasters) {
            if (
              strand.role !== Role.HAIR_SIDE ||
              strand.meta.group !== 'hair' ||
              strand.meta.zIndex > fringeLast.meta.zIndex ||
              !drivesFringeEffects(liveAlpha(strand))
            )
              continue;
            this.drawPartMesh(strand, through * angle * strand.liveOpacity, 0, 0, 0, 6);
          }
          for (const strand of layers.fringe) {
            if (drivesFringeEffects(liveAlpha(strand)))
              this.drawPartMesh(strand, strand.liveOpacity, 0, 0, 0, 6);
          }
          this.bindMask();
        } else {
          this.setStencilTest(true);
          gl.clear(gl.STENCIL_BUFFER_BIT);
          this.setColorMask(false);
          gl.stencilFunc(gl.ALWAYS, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          for (const strand of layers.fringe) {
            if (drivesFringeEffects(liveAlpha(strand))) this.drawPartMesh(strand, 1, 0, 0, 0, 2);
          }
          this.setColorMask(true);
          gl.stencilFunc(gl.EQUAL, 1, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        }

        for (let li = 0; li < this.lashThroughParts.length; li++) {
          const tp = this.lashThroughParts[li];
          if (tp.meta.visible && tp.liveOpacity > 0.02) {
            this.drawPartMesh(tp, tp.liveOpacity * 0.28, 0, 0, 0, 0);
          }
        }

        for (let bi = 0; bi < this.browParts.length; bi++) {
          const bp = this.browParts[bi];
          if (bp.meta.visible && bp.liveOpacity > 0.02) {
            this.drawPartMesh(bp, bp.liveOpacity * 0.68, 0, 0, 0, 0);
          }
        }

        if (through !== undefined) this.endClip();
        else this.setStencilTest(false);
      }
    }

    if (clipBound) this.endClip();

    if (options.showMeshWireframe) {
      const wfCol = resolveWireframeColor(options);
      gl.uniform3f(this.uShadowCol, wfCol[0], wfCol[1], wfCol[2]);
      this.setBlend(true, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      for (const part of this.parts) {
        if (!part.meta.visible || part.liveOpacity <= 0.05) continue;
        this.drawPartMesh(part, 0.48, 0, 0, 0, 1);
      }
      gl.uniform3f(
        this.uShadowCol,
        FRINGE_SHADOW_COLOR[0],
        FRINGE_SHADOW_COLOR[1],
        FRINGE_SHADOW_COLOR[2]
      );
    }

    // Leave no dangling VAO bound after frame completion
    gl.bindVertexArray(null);
    this.cachedVao = null;
  }

  public isOpaqueAtClientPoint(clientX: number, clientY: number, alphaThreshold = 12): boolean {
    if (this.disposed || this.gl.isContextLost()) return false;
    const rect = this.canvas.getBoundingClientRect();
    const coords = resolveCanvasPixelCoords(
      clientX,
      clientY,
      rect,
      this.canvas.width,
      this.canvas.height
    );
    if (!coords) return false;
    this.hitPixel[3] = 0;
    this.gl.readPixels(
      coords.glX,
      coords.glY,
      1,
      1,
      this.gl.RGBA,
      this.gl.UNSIGNED_BYTE,
      this.hitPixel
    );
    return this.hitPixel[3] >= alphaThreshold;
  }

  /** Midpoint of the eyes at rest, in client pixels, in the view last drawn. */
  public faceClientPoint(): { x: number; y: number } | null {
    const m = this.manifest;
    if (!m || this.disposed) return null;
    const r = this.canvas.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    // Same fit, zoom and pan as the vertex shader.
    const modelAspect = m.canvasWidth / m.canvasHeight;
    const viewAspect = r.width / r.height;
    const sx = viewAspect > modelAspect ? modelAspect / viewAspect : 1;
    const sy = viewAspect > modelAspect ? 1 : viewAspect / modelAspect;
    const zoom = Number.isFinite(this.cachedZoom) ? this.cachedZoom : 1;
    const panX = Number.isFinite(this.cachedPanX) ? this.cachedPanX : 0;
    const panY = Number.isFinite(this.cachedPanY) ? this.cachedPanY : 0;
    const ex = (m.eyeLCenter[0] + m.eyeRCenter[0]) / 2;
    const ey = (m.eyeLCenter[1] + m.eyeRCenter[1]) / 2;
    const clipX = ((ex / m.canvasWidth) * 2 - 1) * sx * zoom + panX;
    const clipY = -((ey / m.canvasHeight) * 2 - 1) * sy * zoom + panY;
    return { x: r.left + ((clipX + 1) / 2) * r.width, y: r.top + ((1 - clipY) / 2) * r.height };
  }

  public captureSnapshot(): string {
    return this.canvas.toDataURL('image/png');
  }

  private releaseContext(): void {
    if (!this.gl.isContextLost()) this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }

  public dispose(options?: Live2DWebGLDisposeOptions): void {
    if (this.disposed) return;
    this.loadVersion++;
    this.disposed = true;
    this.onContextRestoredCallback = null;
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);
    const gl = this.gl;

    if (!this.contextLost && !gl.isContextLost()) {
      for (const entry of this.rigCache) {
        this.releaseParts(entry.parts);
      }
      gl.bindVertexArray(null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
      gl.deleteProgram(this.program);
      if (this.clipFbo) gl.deleteFramebuffer(this.clipFbo);
      if (this.clipTex) gl.deleteTexture(this.clipTex);
    }
    // GL can be live even when rebuilding the program failed and the old handles are invalid.
    if (options?.releaseContext) this.releaseContext();
    this.clipFbo = null;
    this.clipTex = null;
    this.rigCache = [];
    this.dropCharacter();
    this.manifest = null;
    this.resetGlStateCache();
  }
}
