import type { StrandSpec } from '../engine/strandBend.ts';
import type { PartMesh } from '../engine/partMesh.ts';
import type { CharacterId } from '../characters/types';

export type ParamId =
  | 'ParamAngleX'
  | 'ParamAngleY'
  | 'ParamAngleZ'
  | 'ParamEyeLOpen'
  | 'ParamEyeROpen'
  | 'ParamEyeLSmile'
  | 'ParamEyeRSmile'
  | 'ParamEyeBallX'
  | 'ParamEyeBallY'
  | 'ParamEyeBallDiffX'
  | 'ParamEyeBallDiffY' // how far each eye's gaze is from the shared one
  | 'ParamEyeStarry'
  | 'ParamEyeHeart'
  | 'ParamBrowLY'
  | 'ParamBrowRY'
  | 'ParamBrowLAngle'
  | 'ParamBrowRAngle'
  | 'ParamBrowLForm'
  | 'ParamBrowRForm'
  | 'ParamMouthOpenY'
  | 'ParamMouthForm'
  | 'ParamMouthFunnel'
  | 'ParamMouthPucker'
  | 'ParamMouthX'
  // The finer mouth and nose shapes a face tracker reports, under the names trackers use for them.
  | 'ParamMouthTongueOut'
  | 'ParamMouthPress'
  | 'ParamMouthShrug'
  | 'ParamMouthUpperUp'
  | 'ParamMouthLowerDown'
  | 'ParamNoseSneer'
  | 'ParamCheekPuff'
  | 'ParamCheek'
  | 'ParamBodyAngleX'
  | 'ParamBodyAngleY'
  | 'ParamBodyAngleZ'
  | 'ParamBodyPosX'
  | 'ParamBodyPosY'
  | 'ParamBodyPosZ' // the whole body shifting: sideways, up, toward the viewer
  | 'ParamArmL'
  | 'ParamArmR'
  | 'ParamPose'
  | 'ParamPoseB'
  | 'ParamBreath'
  | 'ParamCatEarGlow'
  // Multi-Stage Pendulum Outputs
  | 'ParamHairFront'
  | 'ParamHairSide1'
  | 'ParamHairSide2'
  | 'ParamHairBack1'
  | 'ParamHairBack2'
  | 'ParamHairBackOut1'
  | 'ParamHairBackOut2'
  | 'ParamAhoge'
  | 'ParamCatEarBounce'
  | 'ParamEyeJellyX'
  | 'ParamEyeJellyY'
  | 'ParamLashWiggle'
  | 'ParamSkirtSway'
  | 'ParamSkirtSway2'
  | 'ParamRibbonSway'
  | 'ParamTailSway'
  | 'ParamBustX'
  | 'ParamBustY'
  | 'ParamHeadRibbon1'
  | 'ParamHeadRibbon2'
  | 'ParamHeadPendant';

export type ParamGroupId = 'head' | 'eyes' | 'brows' | 'mouth' | 'body' | 'physics';

export interface ParamDefinition {
  id: ParamId;
  label: string;
  labelZh: string;
  group: ParamGroupId;
  min: number;
  max: number;
  defaultValue: number;
  step: number;
  unit?: string;
  readOnlyPhysics?: boolean;
}

export type ParamValues = Record<ParamId, number>;

export interface PartRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type {
  CharacterId,
  CharacterRenderConfig,
  ParsedRigManifest as RigManifest,
  RigCapabilities,
} from '../characters/types';

export type { PartAngleFade } from '../engine/angleFade.ts';

import type { PartAngleFade } from '../engine/angleFade.ts';

export const PART_GROUPS = ['hair', 'head', 'face', 'accessory', 'body'] as const;

export interface Live2DPartMeta {
  id: string;
  name: string;
  nameZh: string;
  group: (typeof PART_GROUPS)[number];
  src: string;
  zIndex: number;
  /** Optional relative draw-order anchor resolved against part IDs or semantic layer tokens. */
  zAnchor?: PartZAnchor;
  pivot: [number, number];
  bounds: PartRect;
  meshCols: number;
  meshRows: number;
  visible: boolean;
  opacity: number;
  clipBy?: string;
  /** With clipBy: draw the part only where the clip part is NOT (Cubism's inverted mask). */
  clipInvert?: boolean;
  /** Never drawn itself; only used as another part's clip mask (clipBy). */
  maskOnly?: boolean;
  /** Opt-in (or explicit opt-out) for cybernetic LED glow on cat_ear layers. */
  ledGlow?: boolean;
  /** Cubism-style blend: 'multiply' darkens what is under the part (a shadow drawn as a multiply layer). Applies when the part is clipped. */
  blend?: 'multiply';
  /**
   * Deform exactly like another part's role: 'face_base' makes a shading or highlight layer laid over the
   * face follow the face's own procedural motion (same bounds give the same mesh coordinates), without
   * the face's shader blush and without standing in for the face when the jaw line is read.
   */
  roleAs?: 'face_base';
  /**
   * A body part deliberately carried by a head deformer (a neck whose top follows the jaw while
   * its foot stays in the collar). Without it a head deformer refuses body-following parts.
   */
  rideHead?: boolean;
  /** Keeps this part's `at` point (canvas px) locked onto the live position of the same point on `part`. */
  grip?: PartGrip;
  /** Fades the part in or out as the head turns or nods (see angleFade.ts). Applies while the head deformers run. */
  angleOpacity?: PartAngleFade;
  /**
   * Declared role (snake_case PartRole name, e.g. "eye_lashes_upper"). Decides how the engine
   * moves the part and which deformers may carry it. Omitted: guessed from the id.
   */
  role?: string;
  /** Declared side: the character's own left (L), right (R) or centre (C). Omitted: from the id. */
  side?: 'L' | 'R' | 'C';
  /**
   * Custom mesh (canvas px vertices + triangles + hash).
   * Without it the part is drawn on a meshCols x meshRows grid over its box.
   */
  mesh?: PartMesh;
  /**
   * Gravity drape for loose cloth inside a rigid part (a wide sleeve's hem below the hand).
   * Weights 0 (rigid) to 1 (free hem) on a (cols+1) x (rows+1) grid over the part's box,
   * row-major from the top. The weighted cloth swings with the cloth physics and keeps
   * hanging down while the part rotates. Used by arm parts.
   */
  drape?: PartDrape;
  /**
   * Arm parts posed against the body (a hand on the chest, an arm hugging something): 0 hangs
   * from the shoulder as a rigid limb (default), 1 moves every point with the torso under it,
   * so the hand stays where it touches the body while the body turns.
   */
  followBody?: number;
  /**
   * A rigid part worn on the head (a hat, a strap): on the arc-face head turn it moves as one
   * piece with the head surface at `at` (canvas px), taking the motion that hair of `kind`
   * has there. Without it such parts move point by point with their role's field.
   */
  headAnchor?: { at: readonly [number, number]; kind: 'bangs' | 'side' | 'back' | 'headwear' };
  /**
   * Front hair split into strand groups (rigging spec: a fringe in pieces): on the arc-face
   * turn the whole piece swings about its roots by the turn at its own centre, so the pieces
   * on the near side spread apart and those on the far side close up instead of stretching.
   */
  strandGroup?: boolean | number;
  /**
   * The back of the head as a globe in three layers (rigging spec §5.3): `base` keeps the round
   * outline on the head, `fill` (painted wider, clipped to the base) rolls out from behind as
   * the head turns, `line` is the outline drawn over both and moves with the base. `behind` is
   * the back of the head: drawn below all of them, hidden from the front, it comes out on the
   * side the head turns away from (render.headSolid.back).
   */
  globeLayer?: 'base' | 'fill' | 'line' | 'behind';
  /** A strand of back hair that bends along its own centre line, root still, tip swinging most. */
  strand?: StrandSpec;
  /**
   * Optional hair deformation regime for `hair_bangs` and `hair_side` parts:
   * `'tuft'` runs a 360° root-anchored cantilever beam (also auto-enabled when omitted with
   * `pivotRelY > 0.70`); `'hang'` forces standard downward-hanging hair sway.
   */
  hairMode?: 'hang' | 'tuft';
  /**
   * Long hanging hair (a twintail) that swings as one piece from its root. Without it a
   * twintail turns rigidly with the head, which flings a long one sideways on a head tilt.
   * With it the root rides the head while the strand turns about the root by the hair pendulum
   * and keeps hanging. Twintail role only.
   */
  swing?: TwintailSwing;
}

export interface TwintailSwing {
  /** Turn of the whole strand at full hair swing, radians (0..1.5). */
  amp: number;
  /** Share of the head's roll the strand still takes (0..1, default 0.25). */
  follow?: number;
  /** Share of the twintail's own bend it keeps on top of the swing (0..1, default 0.35). */
  bend?: number;
}

export interface PartDrape {
  cols: number;
  rows: number;
  weights: number[];
  /** Hem swing in canvas px at full cloth physics. Default 30. */
  amp?: number;
}

export type PartGripMode = 'blend' | 'rigid' | 'pendulum';

export interface PartZAnchor {
  above?: string;
  below?: string;
}

export interface PartGrip {
  part: string;
  at: [number, number];
  /** Optional grip transfer mode: `'blend'` (default), `'rigid'`, or `'pendulum'`. */
  mode?: PartGripMode;
  /** Optional second rest-pose anchor (canvas px) enabling rigid 2-point similarity tracking. */
  at2?: [number, number];
  /** Optional target part for `at2` when distinct from `part`. */
  part2?: string;
}

export interface ExpressionPreset {
  id: string;
  name: string;
  nameZh: string;
  accent: string;
  description: string;
  params: Partial<ParamValues>;
}

export interface VowelPreset {
  id: 'A' | 'I' | 'U' | 'E' | 'O' | 'REST';
  label: string;
  kana: string;
  params: Partial<ParamValues>;
}

export interface PhysicsConfig {
  enabled: boolean;
  hairStiffness: number;
  hairDamping: number;
  eyeJellyIntensity: number;
  clothIntensity: number;
  earBounce: number;
  /** Bust local mesh-deform physics strength (0 = off). */
  bustIntensity: number;
  /** Bust softness: higher = lower spring rate and less damping (longer, looser jiggle). */
  bustSoftness: number;
  breathEnabled: boolean;
  breathSpeed: number;
  breathAmp: number;
  autoBlink: boolean;
  blinkInterval: number;
  ledPulse: boolean;
}

export interface PhysicsExternalForce {
  gravityX: number;
  gravityY: number;
  impulseX: number;
  impulseY: number;
}

export type TrackingMode = 'manual' | 'cursor' | 'gyro' | 'demo' | 'webcam';
export type TrackingSource = 'webcam' | 'iphone';
/** Optional webcam face-tracking frame rate cap (`0` = unlimited / native monitor rate). */
export type WebcamFpsLimit = 0 | 30 | 60;

export interface IPhoneBridgeStatus {
  connected: boolean;
  receiving: boolean;
  iphoneIp: string;
  iphonePort: number;
  listenPort: number;
  pps: number;
  pcIps: string[];
  lastError: string | null;
}

export interface SharedStudioControl {
  characterId?: CharacterId;
  expressionId?: string;
  partVisibility?: Record<string, boolean>;
  calibrateSeq?: number;
  trackingConfig?: Partial<FaceTrackingConfig>;
}

export interface FaceTrackingConfig {
  mode: TrackingMode;
  mirror: boolean;
  privacyMode: boolean;
  smoothing: number;
  headSensitivity: number;
  eyeSensitivity: number;
  mouthSensitivity: number;
  /** Microphone audio lip-sync transition speed multiplier [0.3..1.5] (default 0.75). */
  micLipSpeed: number;
  showLandmarks: boolean;
  audioLipSync: boolean;
  /**
   * Optional FPS cap when webcam tracking is active (`0` = unlimited). It paces the host's loop;
   * pass it to `WebcamFaceTracker.setCaptureFpsLimit()` as well to set the camera's own rate.
   */
  webcamFpsLimit: WebcamFpsLimit;
}

/** The tracking settings a new session starts with: follow the cursor, and keep the camera picture to itself. */
export const DEFAULT_FACE_TRACKING_CONFIG = Object.freeze<FaceTrackingConfig>({
  mode: 'cursor',
  mirror: true,
  privacyMode: true,
  smoothing: 0.35,
  headSensitivity: 1.15,
  eyeSensitivity: 1.15,
  mouthSensitivity: 1.15,
  micLipSpeed: 0.75,
  showLandmarks: true,
  audioLipSync: false,
  webcamFpsLimit: 0,
});

const TRACKING_MODES: readonly TrackingMode[] = ['cursor', 'demo', 'webcam', 'manual', 'gyro'];

/** What kind of value each tracking setting takes. */
const TRACKING_SETTING_KINDS: {
  readonly [K in keyof FaceTrackingConfig]: 'mode' | 'switch' | 'amount' | 'lipSpeed' | 'fpsLimit';
} = {
  mode: 'mode',
  mirror: 'switch',
  privacyMode: 'switch',
  smoothing: 'amount',
  headSensitivity: 'amount',
  eyeSensitivity: 'amount',
  mouthSensitivity: 'amount',
  micLipSpeed: 'lipSpeed',
  showLandmarks: 'switch',
  audioLipSync: 'switch',
  webcamFpsLimit: 'fpsLimit',
};

/**
 * `base` with the usable settings of `patch` laid over it. A patch comes from other windows and
 * from saved state, so a setting that is missing, null or of the wrong kind leaves the base value
 * as it was. That keeps privacyMode on unless something really turns it off.
 */
export function mergeTrackingConfig(
  base: FaceTrackingConfig,
  patch?: Partial<FaceTrackingConfig> | null
): FaceTrackingConfig {
  const merged: FaceTrackingConfig = { ...base };
  if (patch === null || typeof patch !== 'object') return merged;
  const incoming = patch as Record<string, unknown>;
  const settings = merged as unknown as Record<string, unknown>;
  for (const [name, kind] of Object.entries(TRACKING_SETTING_KINDS)) {
    const value = incoming[name];
    if (kind === 'lipSpeed') {
      if (typeof value === 'number' && Number.isFinite(value)) {
        settings[name] = Math.max(0.3, Math.min(1.5, value));
      }
      continue;
    }
    const usable =
      kind === 'switch'
        ? typeof value === 'boolean'
        : kind === 'amount'
          ? typeof value === 'number' && Number.isFinite(value)
          : kind === 'fpsLimit'
            ? value === 0 || value === 30 || value === 60
            : (TRACKING_MODES as readonly unknown[]).includes(value);
    if (usable) settings[name] = value;
  }
  return merged;
}

/** The starting settings, with `overrides` laid over them. */
export const createDefaultTrackingConfig = (
  overrides?: Partial<FaceTrackingConfig> | null
): FaceTrackingConfig => mergeTrackingConfig(DEFAULT_FACE_TRACKING_CONFIG, overrides);

export interface TrackingTelemetry {
  active: boolean;
  /** Face detections per second. */
  fps: number;
  /**
   * Webcam frames per second that really reach the page. A dim room, the camera or a busy machine
   * can keep it below the requested rate. Unset for sources without a camera track.
   */
  cameraFps?: number;
  faceDetected: boolean;
  confidence: number;
  headYaw: number;
  headPitch: number;
  headRoll: number;
  jawOpen: number;
  eyeBlinkL: number;
  eyeBlinkR: number;
  error?: string;
}

export interface RenderOptions {
  showMeshWireframe: boolean;
  /** Optional RGB [0..1] override for the mesh wireframe overlay. */
  wireframeColor?: readonly [number, number, number] | null;
  showPivots: boolean;
  showBounds: boolean;
  /** The viewer's switch for the rig's head deformers: on unless set to false. A rig without deformers ignores it. */
  head9AxisEnabled?: boolean;
  backgroundStyle: 'studio' | 'transparent' | 'dark' | 'chroma' | 'image' | 'md3';
  backgroundImageUrl?: string | null;
  /** Which MD3 baseline backdrop the 'md3' style shows (an id from src/stage/md3Backdrops.ts). */
  backgroundColorId?: string | null;
  zoom: number;
  panX: number;
  panY: number;
  /**
   * Fixed animation clock in seconds for time-driven effects (sparkle, idle sway). Omit to use
   * the live clock; headless renders pass a constant so the same data gives the same image.
   */
  timeSec?: number;
}

export const PARAM_DEFINITIONS: ParamDefinition[] = [
  // Head
  {
    id: 'ParamAngleX',
    label: 'Angle X',
    labelZh: '左右转 (X)',
    group: 'head',
    min: -30,
    max: 30,
    defaultValue: 0,
    step: 0.5,
    unit: '°',
  },
  {
    id: 'ParamAngleY',
    label: 'Angle Y',
    labelZh: '上下抬 (Y)',
    group: 'head',
    min: -30,
    max: 30,
    defaultValue: 0,
    step: 0.5,
    unit: '°',
  },
  {
    id: 'ParamAngleZ',
    label: 'Angle Z',
    labelZh: '倾斜 (Z)',
    group: 'head',
    min: -30,
    max: 30,
    defaultValue: 0,
    step: 0.5,
    unit: '°',
  },

  // Eyes
  {
    id: 'ParamEyeLOpen',
    label: 'Left Eye Open',
    labelZh: '左眼开合',
    group: 'eyes',
    min: 0,
    max: 1.25,
    defaultValue: 1,
    step: 0.01,
  },
  {
    id: 'ParamEyeROpen',
    label: 'Right Eye Open',
    labelZh: '右眼开合',
    group: 'eyes',
    min: 0,
    max: 1.25,
    defaultValue: 1,
    step: 0.01,
  },
  {
    id: 'ParamEyeLSmile',
    label: 'Left Eye Smile',
    labelZh: '左眼微笑',
    group: 'eyes',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamEyeRSmile',
    label: 'Right Eye Smile',
    labelZh: '右眼微笑',
    group: 'eyes',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamEyeBallX',
    label: 'Gaze X',
    labelZh: '视线水平',
    group: 'eyes',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamEyeBallY',
    label: 'Gaze Y',
    labelZh: '视线垂直',
    group: 'eyes',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamEyeBallDiffX',
    label: 'Eyes Apart X',
    labelZh: '双眼视线差 (X)',
    group: 'eyes',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamEyeBallDiffY',
    label: 'Eyes Apart Y',
    labelZh: '双眼视线差 (Y)',
    group: 'eyes',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamEyeStarry',
    label: 'Starry Eyes',
    labelZh: '星星眼',
    group: 'eyes',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },

  // Brows
  {
    id: 'ParamBrowLY',
    label: 'Left Brow Y',
    labelZh: '左眉高低',
    group: 'brows',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamBrowRY',
    label: 'Right Brow Y',
    labelZh: '右眉高低',
    group: 'brows',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamBrowLAngle',
    label: 'Left Brow Angle',
    labelZh: '左眉倾角',
    group: 'brows',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamBrowRAngle',
    label: 'Right Brow Angle',
    labelZh: '右眉倾角',
    group: 'brows',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamBrowLForm',
    label: 'Left Brow Arch',
    labelZh: '左眉弯曲',
    group: 'brows',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamBrowRForm',
    label: 'Right Brow Arch',
    labelZh: '右眉弯曲',
    group: 'brows',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },

  // Mouth
  {
    id: 'ParamMouthOpenY',
    label: 'Mouth Open',
    labelZh: '张口幅度',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthForm',
    label: 'Mouth Form',
    labelZh: '嘴角弧度',
    group: 'mouth',
    min: -1,
    max: 1,
    defaultValue: 0.25,
    step: 0.01,
  },
  {
    id: 'ParamMouthFunnel',
    label: 'Mouth Funnel',
    labelZh: '圆唇 (O)',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthPucker',
    label: 'Mouth Pucker',
    labelZh: '嘟嘴 (U)',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthX',
    label: 'Mouth X',
    labelZh: '嘴角偏移',
    group: 'mouth',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthTongueOut',
    label: 'Tongue',
    labelZh: '伸舌',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthPress',
    label: 'Lips Pressed',
    labelZh: '抿嘴',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthShrug',
    label: 'Lip Shrug',
    labelZh: '撇嘴',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthUpperUp',
    label: 'Upper Lip Raised',
    labelZh: '上唇上提',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamMouthLowerDown',
    label: 'Lower Lip Dropped',
    labelZh: '下唇下压',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamNoseSneer',
    label: 'Nose Wrinkle',
    labelZh: '皱鼻子',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamCheekPuff',
    label: 'Cheek Puff',
    labelZh: '鼓腮',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamCheek',
    label: 'Cheek Blush',
    labelZh: '脸颊红晕',
    group: 'mouth',
    min: 0,
    max: 1,
    defaultValue: 0.22,
    step: 0.01,
  },

  // Body & FX
  {
    id: 'ParamBodyAngleX',
    label: 'Body X',
    labelZh: '身体左右转',
    group: 'body',
    min: -15,
    max: 15,
    defaultValue: 0,
    step: 0.5,
    unit: '°',
  },
  {
    id: 'ParamBodyAngleY',
    label: 'Body Y',
    labelZh: '身体前后仰',
    group: 'body',
    min: -10,
    max: 10,
    defaultValue: 0,
    step: 0.5,
    unit: '°',
  },
  {
    id: 'ParamBodyAngleZ',
    label: 'Body Z',
    labelZh: '身体倾斜',
    group: 'body',
    min: -12,
    max: 12,
    defaultValue: 0,
    step: 0.5,
    unit: '°',
  },
  {
    id: 'ParamBodyPosX',
    label: 'Body Shift X',
    labelZh: '身体横移',
    group: 'body',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.02,
  },
  {
    id: 'ParamBodyPosY',
    label: 'Body Shift Y',
    labelZh: '身体纵移',
    group: 'body',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.02,
  },
  {
    id: 'ParamBodyPosZ',
    label: 'Body Lean In',
    labelZh: '身体前探',
    group: 'body',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.02,
  },
  {
    id: 'ParamArmL',
    label: 'Left Arm',
    labelZh: '左臂摆动',
    group: 'body',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.02,
  },
  {
    id: 'ParamArmR',
    label: 'Right Arm',
    labelZh: '右臂摆动',
    group: 'body',
    min: -1,
    max: 1,
    defaultValue: 0,
    step: 0.02,
  },
  {
    id: 'ParamBreath',
    label: 'Breath',
    labelZh: '呼吸',
    group: 'body',
    min: 0,
    max: 1,
    defaultValue: 0.5,
    step: 0.01,
  },
  {
    id: 'ParamCatEarGlow',
    label: 'Cat Ear LED',
    labelZh: '猫耳灯效',
    group: 'body',
    min: 0,
    max: 1.5,
    defaultValue: 0.9,
    step: 0.01,
  },

  // Physics Outputs
  {
    id: 'ParamHairFront',
    label: 'Bangs',
    labelZh: '前刘海',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHairSide1',
    label: 'Side Hair Mid',
    labelZh: '侧发中段',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHairSide2',
    label: 'Side Hair Tip',
    labelZh: '侧发发梢',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHairBack1',
    label: 'Back Hair Mid',
    labelZh: '后发中段',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHairBack2',
    label: 'Back Hair Tip',
    labelZh: '后发发尾',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHairBackOut1',
    label: 'Outer Back Hair Mid',
    labelZh: '外层后发中段',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHairBackOut2',
    label: 'Outer Back Hair Tip',
    labelZh: '外层后发发尾',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamAhoge',
    label: 'Ahoge',
    labelZh: '呆毛',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamCatEarBounce',
    label: 'Cat Ear',
    labelZh: '猫耳弹性',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamEyeJellyX',
    label: 'Eye Jelly X',
    labelZh: '眼部高光 X',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamEyeJellyY',
    label: 'Eye Jelly Y',
    labelZh: '眼部高光 Y',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamLashWiggle',
    label: 'Lash Wiggle',
    labelZh: '睫毛微颤',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamSkirtSway',
    label: 'Skirt',
    labelZh: '裙摆',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamRibbonSway',
    label: 'Ribbon',
    labelZh: '飘带与腰包',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamTailSway',
    label: 'Whale Tail',
    labelZh: '鲸鱼尾摆',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamBustX',
    label: 'Bust Sway',
    labelZh: '胸部左右摇',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamBustY',
    label: 'Bust Bounce',
    labelZh: '胸部上下摇',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHeadRibbon1',
    label: 'Head ribbon bend',
    labelZh: '头饰飘带中段',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHeadRibbon2',
    label: 'Head ribbon ends',
    labelZh: '头饰飘带末端',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
  {
    id: 'ParamHeadPendant',
    label: 'Head pendant',
    labelZh: '头饰垂坠',
    group: 'physics',
    min: -1.2,
    max: 1.2,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },

  // New parameters go at the end: the studio sends frames to OBS as a bare list in this order,
  // and a source that still runs an older version only reads the start of it.
  {
    // Drives nothing by itself: a rig's blends show its heart layers with it.
    id: 'ParamEyeHeart',
    label: 'Heart Eyes',
    labelZh: '爱心眼',
    group: 'eyes',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    // Drives nothing by itself: a rig's blends swap in its other arms (a raised pose) with it.
    id: 'ParamPose',
    label: 'Pose',
    labelZh: '姿势切换',
    group: 'body',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    // A second pose of the same kind.
    id: 'ParamPoseB',
    label: 'Pose B',
    labelZh: '姿势切换 B',
    group: 'body',
    min: 0,
    max: 1,
    defaultValue: 0,
    step: 0.01,
  },
  {
    id: 'ParamSkirtSway2',
    label: 'Skirt Hem',
    labelZh: '裙摆下沿',
    group: 'physics',
    min: -1.5,
    max: 1.5,
    defaultValue: 0,
    step: 0.01,
    readOnlyPhysics: true,
  },
];

export function createDefaultParams(): ParamValues {
  const out = {} as ParamValues;
  for (const def of PARAM_DEFINITIONS) {
    out[def.id] = def.defaultValue;
  }
  return out;
}

export const VOWEL_PRESETS: VowelPreset[] = [
  {
    id: 'REST',
    label: '闭',
    kana: '–',
    params: {
      ParamMouthOpenY: 0,
      ParamMouthForm: 0.25,
      ParamMouthFunnel: 0,
      ParamMouthPucker: 0,
      ParamMouthX: 0,
      ParamMouthTongueOut: 0,
      ParamMouthPress: 0,
      ParamMouthShrug: 0,
      ParamMouthUpperUp: 0,
      ParamMouthLowerDown: 0,
    },
  },
  {
    id: 'A',
    label: 'A',
    kana: 'あ',
    params: {
      ParamMouthOpenY: 0.95,
      ParamMouthForm: 0.45,
      ParamMouthFunnel: 0.15,
      ParamMouthPucker: 0,
      ParamMouthX: 0,
      ParamMouthTongueOut: 0,
      ParamMouthPress: 0,
      ParamMouthShrug: 0,
      ParamMouthUpperUp: 0,
      ParamMouthLowerDown: 0,
    },
  },
  {
    id: 'I',
    label: 'I',
    kana: 'い',
    params: {
      ParamMouthOpenY: 0.34,
      ParamMouthForm: 1.0,
      ParamMouthFunnel: 0,
      ParamMouthPucker: 0,
      ParamMouthX: 0,
      ParamMouthTongueOut: 0,
      ParamMouthPress: 0,
      ParamMouthShrug: 0,
      ParamMouthUpperUp: 0,
      ParamMouthLowerDown: 0,
    },
  },
  {
    id: 'U',
    label: 'U',
    kana: 'う',
    params: {
      ParamMouthOpenY: 0.42,
      ParamMouthForm: -0.45,
      ParamMouthFunnel: 0.55,
      ParamMouthPucker: 0.92,
      ParamMouthX: 0,
      ParamMouthTongueOut: 0,
      ParamMouthPress: 0,
      ParamMouthShrug: 0,
      ParamMouthUpperUp: 0,
      ParamMouthLowerDown: 0,
    },
  },
  {
    id: 'E',
    label: 'E',
    kana: 'え',
    params: {
      ParamMouthOpenY: 0.62,
      ParamMouthForm: 0.65,
      ParamMouthFunnel: 0.05,
      ParamMouthPucker: 0,
      ParamMouthX: 0,
      ParamMouthTongueOut: 0,
      ParamMouthPress: 0,
      ParamMouthShrug: 0,
      ParamMouthUpperUp: 0,
      ParamMouthLowerDown: 0,
    },
  },
  {
    id: 'O',
    label: 'O',
    kana: 'お',
    params: {
      ParamMouthOpenY: 0.82,
      ParamMouthForm: -0.35,
      ParamMouthFunnel: 0.95,
      ParamMouthPucker: 0.48,
      ParamMouthX: 0,
      ParamMouthTongueOut: 0,
      ParamMouthPress: 0,
      ParamMouthShrug: 0,
      ParamMouthUpperUp: 0,
      ParamMouthLowerDown: 0,
    },
  },
];

/** No shared expression poses the finer mouth shapes: each one leaves them at rest. */
const FINE_MOUTH_AT_REST = {
  ParamMouthTongueOut: 0,
  ParamMouthPress: 0,
  ParamMouthShrug: 0,
  ParamMouthUpperUp: 0,
  ParamMouthLowerDown: 0,
  ParamNoseSneer: 0,
} as const;

export const EXPRESSION_PRESETS: ExpressionPreset[] = [
  {
    id: 'default',
    name: 'Neutral',
    nameZh: '默认',
    accent: '#2E66E5',
    description: '标准 Live2D 中性待机表情',
    params: {
      ParamEyeLOpen: 1,
      ParamEyeROpen: 1,
      ParamEyeLSmile: 0,
      ParamEyeRSmile: 0,
      ParamEyeStarry: 0,
      ParamBrowLY: 0,
      ParamBrowRY: 0,
      ParamBrowLAngle: 0,
      ParamBrowRAngle: 0,
      ParamBrowLForm: 0,
      ParamBrowRForm: 0,
      ParamMouthOpenY: 0,
      ParamMouthForm: 0.25,
      ParamMouthFunnel: 0,
      ParamMouthPucker: 0,
      ParamMouthX: 0,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.22,
      ParamCatEarGlow: 0.9,
    },
  },
  {
    id: 'happy',
    name: 'Happy',
    nameZh: '开心',
    accent: '#3BA0F2',
    description: '元气开口笑 · 设定集 HAPPY',
    params: {
      ParamEyeLOpen: 0.94,
      ParamEyeROpen: 0.94,
      ParamEyeLSmile: 0.72,
      ParamEyeRSmile: 0.72,
      ParamEyeStarry: 0.35,
      ParamBrowLY: 0.45,
      ParamBrowRY: 0.45,
      ParamBrowLAngle: 0.22,
      ParamBrowRAngle: 0.22,
      ParamBrowLForm: 0.35,
      ParamBrowRForm: 0.35,
      ParamMouthOpenY: 0.86,
      ParamMouthForm: 1.0,
      ParamMouthFunnel: 0.1,
      ParamMouthPucker: 0,
      ParamMouthX: 0,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.85,
      ParamCatEarGlow: 1.38,
    },
  },
  {
    id: 'focused',
    name: 'Focused',
    nameZh: '专注',
    accent: '#1D2C59',
    description: '冷静思索 · 设定集 FOCUSED',
    params: {
      ParamEyeLOpen: 0.82,
      ParamEyeROpen: 0.82,
      ParamEyeLSmile: 0,
      ParamEyeRSmile: 0,
      ParamEyeStarry: 0,
      ParamBrowLY: -0.35,
      ParamBrowRY: -0.35,
      ParamBrowLAngle: -0.45,
      ParamBrowRAngle: -0.45,
      ParamBrowLForm: -0.35,
      ParamBrowRForm: -0.35,
      ParamMouthOpenY: 0,
      ParamMouthForm: -0.38,
      ParamMouthFunnel: 0,
      ParamMouthPucker: 0.18,
      ParamMouthX: 0,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.1,
      ParamCatEarGlow: 1.05,
    },
  },
  {
    id: 'amused',
    name: 'Amused',
    nameZh: '俏皮眨眼',
    accent: '#6EF24C',
    description: '单眼 Wink + 歪嘴俏皮笑 · AMUSED',
    params: {
      ParamEyeLOpen: 0.0,
      ParamEyeROpen: 1.02,
      ParamEyeLSmile: 1.0,
      ParamEyeRSmile: 0.4,
      ParamEyeStarry: 0.25,
      ParamBrowLY: 0.22,
      ParamBrowRY: 0.45,
      ParamBrowLAngle: 0.32,
      ParamBrowRAngle: 0.15,
      ParamBrowLForm: 0.25,
      ParamBrowRForm: 0.35,
      ParamMouthOpenY: 0.52,
      ParamMouthForm: 0.92,
      ParamMouthFunnel: 0,
      ParamMouthPucker: 0,
      ParamMouthX: 0.45,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.72,
      ParamCatEarGlow: 1.28,
    },
  },
  {
    id: 'sleepy',
    name: 'Sleepy',
    nameZh: '困倦',
    accent: '#7E93BE',
    description: '轻闭双眼微张嘴 · SLEEPY',
    params: {
      ParamEyeLOpen: 0.0,
      ParamEyeROpen: 0.0,
      ParamEyeLSmile: 0.12,
      ParamEyeRSmile: 0.12,
      ParamEyeStarry: 0,
      ParamBrowLY: -0.28,
      ParamBrowRY: -0.28,
      ParamBrowLAngle: 0.45,
      ParamBrowRAngle: 0.45,
      ParamBrowLForm: -0.15,
      ParamBrowRForm: -0.15,
      ParamMouthOpenY: 0.24,
      ParamMouthForm: -0.22,
      ParamMouthFunnel: 0.55,
      ParamMouthPucker: 0.35,
      ParamMouthX: 0,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.52,
      ParamCatEarGlow: 0.32,
    },
  },
  {
    id: 'shy',
    name: 'Pout / Shy',
    nameZh: '鼓腮害羞',
    accent: '#F472B6',
    description: '脸颊鼓起 + 泛红害羞嘟嘴',
    params: {
      ParamEyeLOpen: 0.92,
      ParamEyeROpen: 0.92,
      ParamEyeLSmile: 0.25,
      ParamEyeRSmile: 0.25,
      ParamEyeStarry: 0,
      ParamBrowLY: 0.2,
      ParamBrowRY: 0.2,
      ParamBrowLAngle: 0.55,
      ParamBrowRAngle: 0.55,
      ParamBrowLForm: 0.4,
      ParamBrowRForm: 0.4,
      ParamMouthOpenY: 0.18,
      ParamMouthForm: -0.5,
      ParamMouthFunnel: 0.4,
      ParamMouthPucker: 0.95,
      ParamMouthX: -0.25,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0.92,
      ParamCheek: 1.0,
      ParamCatEarGlow: 0.72,
    },
  },
  {
    id: 'surprised',
    name: 'Starry / Wow',
    nameZh: '星芒惊喜',
    accent: '#5FD3F3',
    description: '语核四芒星亮眼 + 圆唇 O 型 + 猫耳高亮',
    params: {
      ParamEyeLOpen: 1.22,
      ParamEyeROpen: 1.22,
      ParamEyeLSmile: 0.15,
      ParamEyeRSmile: 0.15,
      ParamEyeStarry: 1.0,
      ParamBrowLY: 0.9,
      ParamBrowRY: 0.9,
      ParamBrowLAngle: 0.35,
      ParamBrowRAngle: 0.35,
      ParamBrowLForm: 0.65,
      ParamBrowRForm: 0.65,
      ParamMouthOpenY: 0.82,
      ParamMouthForm: -0.25,
      ParamMouthFunnel: 0.92,
      ParamMouthPucker: 0.45,
      ParamMouthX: 0,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.58,
      ParamCatEarGlow: 1.5,
    },
  },
  {
    id: 'smug',
    name: 'Smug',
    nameZh: '得意坏笑',
    accent: '#A78BFA',
    description: '半眯眼 + 歪嘴自信笑',
    params: {
      ParamEyeLOpen: 0.72,
      ParamEyeROpen: 0.66,
      ParamEyeLSmile: 0.45,
      ParamEyeRSmile: 0.45,
      ParamEyeStarry: 0,
      ParamBrowLY: 0.32,
      ParamBrowRY: -0.22,
      ParamBrowLAngle: -0.35,
      ParamBrowRAngle: -0.15,
      ParamBrowLForm: 0.25,
      ParamBrowRForm: -0.25,
      ParamMouthOpenY: 0,
      ParamMouthForm: 0.85,
      ParamMouthFunnel: 0,
      ParamMouthPucker: 0,
      ParamMouthX: 0.72,
      ...FINE_MOUTH_AT_REST,
      ParamCheekPuff: 0,
      ParamCheek: 0.32,
      ParamCatEarGlow: 1.2,
    },
  },
];

/** Returns true when any parameter channel differs by more than `eps`. */
export function haveParamsChanged(
  prev: ParamValues | null,
  next: ParamValues,
  eps = 1e-3
): boolean {
  if (!prev) return true;
  for (const def of PARAM_DEFINITIONS) {
    const id = def.id;
    if (Math.abs(prev[id] - next[id]) > eps) return true;
  }
  return false;
}
