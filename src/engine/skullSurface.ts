/** Convert face, hair and headwear anchors to a single pose in eye-span units. */
import type { CharacterRenderConfig, RigManifest } from '../types/live2d.ts';
import type { FaceTurnPlace, FaceTurnShape, PitchTriple } from '../characters/types.ts';
import { OutlineFair, traceFairRows, type FairRows } from './outlineFair.ts';
import { FaceProjection } from './faceProjection.ts';
import { RearHair, rimDepth, rearGain } from './rearHair.ts';
import { frontDepth } from './frontHair.ts';
import { HAIR_KEYFORMS, hairKeyformOffset, type HairKind } from './hairKeyforms.ts';
import { Role, followsGaze, isEyeRole, isMouthRole, type RigRole } from './rigRoles.ts';

// Orthographic head in the illustration's eye-line coordinate frame.
// The shared cap is the rest surface for ear sockets, crown and hair roots.
// Distance from eye line to the lower face silhouette in interocular units.
// Measured from the alpha boundary in each bundled illustration's local axes.

// Head yaw at ParamAngleX = 30. The far eye of reference rigs keeps about half its width.
export const TURN_RAD = 0.66;

// Outline of a turned face, measured on a hand-rigged reference model: how far
// each edge moves when the head turns, relative to the same pitch without the
// turn, at the heights in TURN_ROWS (forehead -> chin tip), in units of the front
// face width. Rows: AngleY -30, -15, 0, 15, 30, each at AngleX 15 then 30. Level,
// the near side flattens into the side of the head and the jaw becomes one
// diagonal; looking up the turn barely reshapes the face, looking down it does so
// more. The chin tip swings about 27% of the face width at every pitch, but over
// the last few percent of the height only, so the rows thicken toward the chin:
// spread over a coarser step the swing shears the jaw into a jutting wedge.
const TURN_ROWS = [
  0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.94, 0.97, 0.99, 1,
] as const;

const TURN_NEAR: readonly (readonly number[])[] = [
  [
    0.172, 0.173, 0.176, 0.166, 0.134, 0.109, 0.101, 0.097, 0.094, 0.092, 0.088, 0.097, 0.111,
    0.128, 0.133,
  ], // AngleX 15, AngleY -30
  [
    0.268, 0.33, 0.34, 0.331, 0.286, 0.228, 0.205, 0.198, 0.189, 0.188, 0.179, 0.199, 0.232, 0.257,
    0.275,
  ], // AngleX 30, AngleY -30
  [
    0.117, 0.143, 0.151, 0.149, 0.13, 0.108, 0.09, 0.081, 0.083, 0.087, 0.09, 0.105, 0.113, 0.13,
    0.136,
  ], // AngleX 15, AngleY -15
  [
    0.182, 0.276, 0.298, 0.294, 0.268, 0.219, 0.181, 0.163, 0.169, 0.177, 0.181, 0.206, 0.23, 0.263,
    0.282,
  ], // AngleX 30, AngleY -15
  [
    0.055, 0.114, 0.13, 0.131, 0.124, 0.107, 0.082, 0.063, 0.072, 0.08, 0.092, 0.104, 0.119, 0.131,
    0.145,
  ], // AngleX 15, AngleY 0
  [
    0.111, 0.228, 0.26, 0.262, 0.251, 0.214, 0.163, 0.127, 0.143, 0.158, 0.179, 0.205, 0.231, 0.265,
    0.282,
  ], // AngleX 30, AngleY 0
  [
    0.013, 0.065, 0.082, 0.087, 0.087, 0.073, 0.058, 0.046, 0.053, 0.06, 0.069, 0.078, 0.099, 0.126,
    0.139,
  ], // AngleX 15, AngleY 15
  [
    0.009, 0.124, 0.163, 0.175, 0.175, 0.153, 0.121, 0.095, 0.099, 0.109, 0.119, 0.133, 0.175,
    0.233, 0.273,
  ], // AngleX 30, AngleY 15
  [
    -0.056, 0.016, 0.038, 0.048, 0.049, 0.042, 0.034, 0.034, 0.038, 0.043, 0.046, 0.048, 0.081,
    0.125, 0.14,
  ], // AngleX 15, AngleY 30
  [
    -0.108, 0.03, 0.07, 0.096, 0.102, 0.096, 0.076, 0.068, 0.064, 0.067, 0.07, 0.057, 0.073, 0.163,
    0.226,
  ], // AngleX 30, AngleY 30
];

const TURN_FAR: readonly (readonly number[])[] = [
  [
    0.13, 0.056, 0.025, 0.012, 0.007, 0.012, 0.017, 0.041, 0.062, 0.072, 0.081, 0.091, 0.108, 0.121,
    0.127,
  ], // AngleX 15, AngleY -30
  [
    0.216, 0.115, 0.08, 0.065, 0.062, 0.067, 0.071, 0.114, 0.148, 0.159, 0.177, 0.196, 0.225, 0.249,
    0.264,
  ], // AngleX 30, AngleY -30
  [
    0.054, 0.034, 0.011, 0.002, 0.002, 0.005, 0.01, 0.033, 0.056, 0.063, 0.072, 0.084, 0.107, 0.121,
    0.13,
  ], // AngleX 15, AngleY -15
  [
    0.126, 0.08, 0.056, 0.049, 0.05, 0.057, 0.06, 0.097, 0.136, 0.143, 0.163, 0.185, 0.22, 0.248,
    0.266,
  ], // AngleX 30, AngleY -15
  [
    0.037, 0.006, -0.005, -0.006, -0.004, 0.002, 0.007, 0.023, 0.05, 0.056, 0.061, 0.081, 0.104,
    0.121, 0.129,
  ], // AngleX 15, AngleY 0
  [
    0.081, 0.033, 0.028, 0.032, 0.037, 0.048, 0.051, 0.08, 0.125, 0.131, 0.139, 0.173, 0.213, 0.251,
    0.266,
  ], // AngleX 30, AngleY 0
  [
    -0.022, -0.042, -0.048, -0.048, -0.039, -0.034, -0.021, 0.004, 0.034, 0.039, 0.041, 0.063,
    0.096, 0.117, 0.129,
  ], // AngleX 15, AngleY 15
  [
    -0.029, -0.061, -0.059, -0.049, -0.032, -0.022, -0.005, 0.049, 0.093, 0.097, 0.11, 0.15, 0.208,
    0.249, 0.267,
  ], // AngleX 30, AngleY 15
  [
    -0.038, -0.079, -0.086, -0.083, -0.067, -0.063, -0.046, -0.017, 0.015, 0.024, 0.03, 0.048,
    0.078, 0.113, 0.132,
  ], // AngleX 15, AngleY 30
  [
    -0.088, -0.141, -0.133, -0.116, -0.09, -0.077, -0.046, 0.02, 0.06, 0.067, 0.087, 0.13, 0.192,
    0.248, 0.272,
  ], // AngleX 30, AngleY 30
];

function sampleRows(t: readonly number[], f: number): number {
  f = Math.max(0, Math.min(1, f));
  let i = 0;
  while (i < TURN_ROWS.length - 2 && TURN_ROWS[i + 1] < f) i++;
  const g0 = TURN_ROWS[i],
    g1 = TURN_ROWS[i + 1];
  return t[i] + ((t[i + 1] - t[i]) * (f - g0)) / (g1 - g0);
}

/** Edge shift toward the turn at height f, for |yaw| and pitch in [-1, 1]. */
function turnShift(
  t: readonly (readonly number[])[],
  yaw: number,
  pitch: number,
  f: number
): number {
  const a = Math.min(1, Math.abs(yaw));
  const pt = (Math.max(-1, Math.min(1, pitch)) + 1) * 2;
  const pi = Math.min(3, Math.floor(pt)),
    pf = pt - pi;
  const at = (row: number) => {
    const half = sampleRows(t[row * 2], f);
    return a <= 0.5 ? half * a * 2 : half + (sampleRows(t[row * 2 + 1], f) - half) * (a * 2 - 1);
  };
  return at(pi) + (at(pi + 1) - at(pi)) * pf;
}

// How far painted features swing with the turn, by pitch (AngleY -30 ... 30),
// relative to a level head. Looking up, the face plane tips back and the features
// travel a shorter arc; looking down they travel a longer one.
const EYE_SWAY = [1.11, 1.02, 0.955, 0.79, 0.63] as const;

const NOSE_SWAY = [1.13, 1.05, 0.99, 0.88, 0.79] as const;

const MOUTH_SWAY = [1.08, 1.04, 0.99, 0.93, 0.875] as const;

// Tilt of the face's horizontal lines (eye line, brows, mouth) on a turn, per unit
// turn. Level, the near side drops and the far side lifts a little; looking down the
// lines bow into a U and the far side lifts steeply; looking up they bow into an n,
// so the tilt reverses and the far side drops (rigging spec §5.2, §5.4).
const TILT_LEVEL = 0.074;

const TILT_UP = 0.62;

const TILT_DOWN = 0.65;

const DEFAULT_FACE_TURN_SHAPE: Required<FaceTurnShape> = {
  farEye: 0,
  tiltLevel: TILT_LEVEL,
  tiltUp: TILT_UP,
  tiltDown: TILT_DOWN,
  foreheadUp: 0,
  lowerDown: 0,
  bow: 1,
  mouthBow: 0,
  neckUp: 0,
  jawShadowUp: 0,
  sideHairNear: 0,
  pitchExtra: 0,
  pitchExtraDown: 0,
  mouthDown: 0,
  neckFlareUp: 0,
  neckHang: 0,
  eyeInside: 0,
  eyeArch: 0,
  eyeLidDown: 0,
};

// Vertical squeeze of the eyes about the eye line, per unit of pitch, after the reference
// rig: looking up they hold their height, looking down the lids narrow them.
const EYE_OPEN_UP = -0.016;

const EYE_OPEN_DOWN = 0.111;

// Added on a full turn, for the eye turning away and the one turning toward the viewer.
const EYE_FAR_UP = 0.064;

const EYE_FAR_DOWN = 0.075;

const EYE_NEAR_DOWN = 0.032;

// Width of a fully turned face relative to the front view. The turn foreshortens
// linearly with the angle, the way a rig blends its front and side keyframes: half
// way round the face is already half as narrowed, so even a small turn reads as one.
const TURN_SQUEEZE = 0.717;

// How far the ears move against a full nod, in spans.
const EAR_PITCH = 0.13;

// Extra travel of the fringe over the eyes on a full turn and a full pitch, in spans.
const BANGS_LEAD_X = 0.15;

const FRINGE_UP_TURN = 0.92;

/** Height (eye spans below the eye line) above which the forehead starts to go with that hair. */
const FOREHEAD_FOLLOW_V = 0.1;

const BANGS_LEAD_Y = 0;

/**
 * Hair and headwear move by the reference rig's hair keyforms. Cat ears stand on the
 * fringe's crown; other headwear follows the reference's headdress.
 */
function hairKindOf(role: RigRole): HairKind | null {
  switch (role) {
    case Role.HAIR_BANGS:
    case Role.CAT_EAR:
    case Role.HEAD_FIN:
      return 'bangs';
    case Role.HAIR_SIDE:
      return 'side';
    case Role.BACK_HAIR_WARP:
    case Role.HAIR_BACK_STRAND:
    case Role.TWINTAIL:
      return 'back';
    case Role.AHOGE:
    case Role.MAID_HEADDRESS:
    case Role.PROP_HEAD:
      return 'headwear';
    default:
      return null;
  }
}

export interface AlphaMap {
  w: number;
  h: number;
  data: Uint8Array;
}

/** Front-view face outline in the eye-line frame (interocular span units). */
export interface FaceProfile {
  v0: number;
  step: number;
  L: Float32Array;
  R: Float32Array;
  top: number;
  bot: number;
  width: number;
  /** Outermost left and right edges over all rows. */
  left: number;
  right: number;
}

function sampleTable(t: readonly number[], f: number): number {
  const x = Math.max(0, Math.min(1, f)) * (t.length - 1);
  const i = Math.min(t.length - 2, Math.floor(x));
  return t[i] + (t[i + 1] - t[i]) * (x - i);
}

/** Room left between the far eye's outer corner and the face's outline, in eye distances. */
const EYE_INSIDE_MARGIN = 0.02;

/**
 * The hair and headwear as one solid on the head: a dome (ear height up) on a cylinder (below),
 * turned about its middle by real rotation. Lengths in eye spans, angles in radians.
 */
interface HeadSolid {
  /** Middle of the dome's base in the eye-line frame. */
  u: number;
  v: number;
  /** Half width, height above the base, depth. */
  a: number;
  b: number;
  d: number;
  turn: number;
  up: number;
  down: number;
  /** Where the neck carries the head at a full turn, and what a full look up / down adds. */
  neck: number;
  neckUp: number;
  neckDown: number;
  /** How far a stiff hat stands in front of the axis. */
  hat: { depth: number } | null;
  /** How far the back of the head lies behind the axis; 0 without such a layer. */
  back: number;
  rearGain: number;
  faceDepth: number;
  hairRoundness?: number;
}

// Auto-synthesized dimensionless eye-span analytic HeadSolid + RearHair parameters (`hairModel: 'analytic'`).
const ANALYTIC_A = 1.55;
const ANALYTIC_B = 1.85;
const ANALYTIC_D = 0.85;
const ANALYTIC_HAIR_ROUNDNESS = 0.55;
const ANALYTIC_PITCH_RAD = 0.295;
const ANALYTIC_NECK_U_FULL = 0.035;
const ANALYTIC_PIVOT_U_FULL = 0.075;
const ANALYTIC_REAR_DEPTH = 0.65;
const ANALYTIC_FRONT_DECAY = 1.8;
const ANALYTIC_BACK_DECAY = 2.2;
const ANALYTIC_CROWN_BLEND_TOP = -0.1;
const ANALYTIC_CROWN_BLEND_BOT = 0.4;

type MutableFaceTurnShape = { -readonly [K in keyof Required<FaceTurnShape>]: number };

export class SkullSurface {
  chin = 1;
  mouth = 0.6;
  eyeAngle = 0;
  active = false;
  x = 0;
  y = 0;
  edgeL = 0;
  edgeR = 0;
  private cx = 0;
  private cy = 0;
  private c = 1;
  private s = 0;
  private size = 1;
  private sinX = 0;
  private cosX = 1;
  private sinY = 0;
  private cosY = 1;
  private yaw = 0;
  private pitch = 0;
  private du = 0;
  private dv = 0;
  profile: FaceProfile | null = null;
  /** Canvas points [inner, outer] of the eye on the canvas' left and right, for eyeInside. */
  eyeEnds: [[number, number], [number, number]][] | null = null;
  /** Set while reading where the eyes were drawn before eyeInside (the hair keeps off that). */
  eyesFree = false;
  /** Set while placing front hair that lies on the round of the skull (hairRootPin.arc). */
  round = false;
  /** Set while placing the back hair's outline, which lies on the head beside the side locks. */
  outline = false;
  /** With outline: the layer behind it, the back of the head, which a turn brings out. */
  behind = false;
  /** Share of its level turn the crown keeps while looking up (0: the measured corner). */
  crownUp = 0;
  /** True when `faceTurn.hairModel === 'analytic'` routes all head roles through one analytic surface. */
  analytic = false;
  private readonly shapeBuf: MutableFaceTurnShape = { ...DEFAULT_FACE_TURN_SHAPE };
  private shape: Required<FaceTurnShape> = this.shapeBuf;
  /** Sideways shift of the face toward the turn, in span units. */
  pivotU = 0;
  /** Sideways shift the neck gives the whole head, in span units. */
  neckU = 0;
  /** Vertical shift the neck gives the whole head when it pitches, in span units. */
  neckV = 0;
  private readonly hair = { du: 0, dv: 0 };
  private readonly rearBuf = { du: 0, dv: 0 };
  private readonly analyticSolid: HeadSolid & { hairRoundness: number } = {
    u: 0,
    v: 0,
    a: ANALYTIC_A,
    b: ANALYTIC_B,
    d: ANALYTIC_D,
    turn: TURN_RAD,
    up: ANALYTIC_PITCH_RAD,
    down: ANALYTIC_PITCH_RAD,
    neck: ANALYTIC_NECK_U_FULL + ANALYTIC_PIVOT_U_FULL,
    neckUp: 0,
    neckDown: 0,
    hat: null,
    back: 0,
    rearGain: 1,
    faceDepth: 0,
    hairRoundness: ANALYTIC_HAIR_ROUNDNESS,
  };
  solid: HeadSolid | null = null;
  private readonly cheeks = new FaceProjection();
  readonly rear = new RearHair();
  // Gaze layers have a slightly different height from the lids.
  private readonly eyeFit = [
    { inner: 0, amount: NaN },
    { inner: 0, amount: NaN },
  ];
  /** Depth of the anchored part's middle in front of the solid's axis; NaN: on its surface. */
  anchorDepth = NaN;

  // The crown, hat and all locks share the same rotation for this pose.
  private turnCos = 1;
  private turnSin = 0;
  private nodDrop = 0;
  private nodSin = 0;
  private carryYaw = 0;

  /** Offset of a point on the solid (or `depth` in front of its axis) as the head turns. */
  private solidOffset(s: HeadSolid, u: number, v: number, depth: number): void {
    const x = u - s.u,
      h = Math.max(0, s.v - v);
    // How far in front of the axis the point lies: full in the middle of the face, falling off
    // evenly to the sides, so the near side opens and the far side closes without a fold.
    let z = depth;
    if (z !== z) {
      const e = Math.min(1, h / s.b),
        side = Math.max(-1, Math.min(1, x / s.a));
      z =
        this.outline && this.rear.active
          ? s.d * rimDepth(x / s.a, h / s.b)
          : s.hairRoundness !== undefined && this.round
            ? s.d * frontDepth(x / s.a, h / s.b, s.hairRoundness)
            : s.d * Math.sqrt(1 - e * e * e * e) * (1 - side * side);
    }
    const dx = x * (this.turnCos - 1) + z * this.turnSin;
    z = z * this.turnCos - x * this.turnSin;
    this.hair.du = dx + this.carryYaw;
    this.hair.dv = h * this.nodDrop - z * this.nodSin;
  }
  /** Where a rigid part takes its offset, in span units; NaN to offset each point. */
  private anchorU = NaN;
  private anchorV = NaN;
  /** The anchor stands on the edge of the crown (a headband ear) rather than on the surface. */
  private anchorLimb = true;

  /**
   * Moves a rigid part as one piece with the hair at a canvas point, raised by lift spans.
   * limb: the point is on the edge of the crown, so a fringe dome treats it as its outline.
   */
  anchorAt(x: number, y: number, lift: number, limb = true): void {
    this.anchorU = ((x - this.cx) * this.c + (y - this.cy) * this.s) / this.size;
    this.anchorV = (-(x - this.cx) * this.s + (y - this.cy) * this.c) / this.size - lift;
    this.anchorLimb = limb;
  }

  /** A HeadSolid from canvas px and degrees. */
  solidFrom(h: NonNullable<CharacterRenderConfig['headSolid']>): HeadSolid {
    const n = this.size,
      rad = Math.PI / 180;
    const uv = (p: readonly [number, number]) => ({
      u: ((p[0] - this.cx) * this.c + (p[1] - this.cy) * this.s) / n,
      v: ((p[1] - this.cy) * this.c - (p[0] - this.cx) * this.s) / n,
    });
    const solid = {
      ...uv(h.at),
      hat: h.headwear ? { depth: h.headwear.depth / n } : null,
      back: (h.back ?? 0) / n,
      rearGain: rearGain(h.backKeys, this.yaw),
      faceDepth: (h.faceDepth ?? 0) / n,
      hairRoundness: h.hairRoundness,
      a: h.radii[0] / n,
      b: h.radii[1] / n,
      d: h.radii[2] / n,
      turn: h.turn * rad,
      up: h.up * rad,
      down: h.down * rad,
      neck: h.neck[0] / n,
      neckUp: h.neck[1] / n,
      neckDown: h.neck[2] / n,
    };
    const yaw = Math.max(-1, Math.min(1, this.yaw));
    const pitch = Math.max(-1, Math.min(1, this.pitch));
    const nod = (pitch > 0 ? solid.up : solid.down) * pitch;
    this.turnCos = Math.cos(solid.turn * yaw);
    this.turnSin = Math.sin(solid.turn * yaw);
    this.nodDrop = 1 - Math.cos(nod);
    this.nodSin = Math.sin(nod);
    this.carryYaw =
      (solid.neck + (pitch > 0 ? solid.neckUp * pitch : -solid.neckDown * pitch)) * yaw;
    if (solid.faceDepth) {
      const tilt =
        -this.sinX *
        (this.shape.tiltLevel +
          this.shape.tiltDown * Math.max(0, -this.sinY) -
          this.shape.tiltUp * Math.max(0, this.sinY));
      this.cheeks.prepare(solid, this.yaw, this.pitch, tilt);
      this.eyeFit[0].amount = this.eyeFit[1].amount = NaN;
    }
    return solid;
  }

  clearAnchor(): void {
    this.anchorDepth = NaN;
    this.anchorU = this.anchorV = NaN;
  }

  /** Traces the front-view face outline row by row in the eye-line frame. */
  buildProfile(a: AlphaMap, b: { x: number; y: number; w: number; h: number }): FaceProfile | null {
    if (!this.active) return null;
    const corners = [
      [b.x, b.y],
      [b.x + b.w, b.y],
      [b.x, b.y + b.h],
      [b.x + b.w, b.y + b.h],
    ];
    let uMin = Infinity,
      uMax = -Infinity,
      vMin = Infinity,
      vMax = -Infinity;
    for (const [x, y] of corners) {
      const u = ((x - this.cx) * this.c + (y - this.cy) * this.s) / this.size;
      const v = (-(x - this.cx) * this.s + (y - this.cy) * this.c) / this.size;
      uMin = Math.min(uMin, u);
      uMax = Math.max(uMax, u);
      vMin = Math.min(vMin, v);
      vMax = Math.max(vMax, v);
    }
    const step = 0.02,
      du = 0.008;
    const n = Math.ceil((vMax - vMin) / step) + 1;
    const L = new Float32Array(n).fill(NaN),
      R = new Float32Array(n).fill(NaN);
    for (let i = 0; i < n; i++) {
      const v = vMin + i * step;
      for (let u = uMin; u <= uMax; u += du) {
        const x = this.cx + (u * this.c - v * this.s) * this.size;
        const y = this.cy + (u * this.s + v * this.c) * this.size;
        const px = Math.floor(((x - b.x) / b.w) * a.w),
          py = Math.floor(((y - b.y) / b.h) * a.h);
        if (px < 0 || py < 0 || px >= a.w || py >= a.h || a.data[py * a.w + px] < 128) continue;
        if (Number.isNaN(L[i])) L[i] = u;
        R[i] = u;
      }
    }
    let first = -1,
      last = -1;
    for (let i = 0; i < n; i++)
      if (!Number.isNaN(L[i])) {
        if (first < 0) first = i;
        last = i;
      }
    if (first < 0 || last - first < 10) return null;
    const m = last - first + 1;
    const pl = new Float32Array(m),
      pr = new Float32Array(m);
    let width = 0,
      left = Infinity,
      right = -Infinity;
    for (let i = 0; i < m; i++) {
      const k = first + i;
      pl[i] = Number.isNaN(L[k]) ? pl[i - 1] : L[k];
      pr[i] = Number.isNaN(R[k]) ? pr[i - 1] : R[k];
      width = Math.max(width, pr[i] - pl[i]);
      left = Math.min(left, pl[i]);
      right = Math.max(right, pr[i]);
    }
    const v0 = vMin + first * step;
    return { v0, step, L: pl, R: pr, top: v0, bot: v0 + (m - 1) * step, width, left, right };
  }

  /** faceTurn.fairOutline: the shift that takes the waves out of the turned outline. */
  readonly fair = new OutlineFair();
  /** Set while the face itself is placed: what follows the face keeps to the plain turn. */
  fairing = false;
  private readonly fairOut = new Float32Array(2);

  /** The cheek-to-chin edges of the front view, finer than the profile. */
  buildFairRows(a: AlphaMap, b: { x: number; y: number; w: number; h: number }): FairRows | null {
    const p = this.profile;
    if (!p) return null;
    const read = (i: number, j: number) =>
      i < 0 || j < 0 || i >= a.w || j >= a.h ? 0 : a.data[j * a.w + i];
    const alphaAt = (u: number, v: number): number => {
      const x = this.cx + (u * this.c - v * this.s) * this.size,
        y = this.cy + (u * this.s + v * this.c) * this.size;
      const px = ((x - b.x) / b.w) * a.w - 0.5,
        py = ((y - b.y) / b.h) * a.h - 0.5;
      const i = Math.floor(px),
        j = Math.floor(py),
        f = px - i,
        g = py - j;
      const top = read(i, j) + (read(i + 1, j) - read(i, j)) * f,
        low = read(i, j + 1) + (read(i + 1, j + 1) - read(i, j + 1)) * f;
      return top + (low - top) * g;
    };
    return traceFairRows(alphaAt, p.left - 0.05, p.right + 0.05, -0.35, p.bot + 0.1);
  }

  prepareFair(rows: FairRows | null, reach: number): void {
    this.fairing = false;
    this.fair.prepare(
      rows,
      this.smooth(Math.abs(this.yaw) / 0.3),
      reach,
      this.size,
      (u, v, out) => {
        const x = this.cx + (u * this.c - v * this.s) * this.size,
          y = this.cy + (u * this.s + v * this.c) * this.size;
        this.project(x, y, Role.FACE_BASE, false);
        out[0] = this.x;
        out[1] = this.y;
        out[2] = x;
        out[3] = y;
      }
    );
  }

  /** Front-view outline edges at height v (writes into edgeL/edgeR and optional out without allocation). */
  evalEdgesAt(v: number, out?: [number, number] | Float32Array): void {
    const p = this.profile!;
    const t = Math.max(0, Math.min(p.L.length - 1, (v - p.v0) / p.step));
    const i = Math.min(p.L.length - 2, Math.floor(t)),
      f = t - i;
    const l = p.L[i] + (p.L[i + 1] - p.L[i]) * f;
    const r = p.R[i] + (p.R[i + 1] - p.R[i]) * f;
    this.edgeL = l;
    this.edgeR = r;
    if (out) {
      out[0] = l;
      out[1] = r;
    }
  }

  /** Front-view outline edges at height v. */
  edgesAt(v: number): [number, number] {
    this.evalEdgesAt(v);
    return [this.edgeL, this.edgeR];
  }

  prepare(m: RigManifest, span: number, yaw: number, pitch: number): void {
    this.active = span > 0;
    if (!this.active) {
      this.analytic = false;
      if (this.solid === this.analyticSolid) {
        this.solid = null;
        this.rear.prepare(0, 0, 0, 0);
      }
      return;
    }
    const [a, b] = m.eyeLCenter,
      [d, e] = m.eyeRCenter;
    this.cx = (a + d) / 2;
    this.cy = (b + e) / 2;
    this.size = span;
    const angle = Math.atan2(b - e, a - d);
    this.c = Math.cos(angle);
    this.s = Math.sin(angle);
    this.chin = m.faceTurn?.chinHeight ?? 1;
    Object.assign(this.shapeBuf, DEFAULT_FACE_TURN_SHAPE);
    if (m.faceTurn?.shape) Object.assign(this.shapeBuf, m.faceTurn.shape);
    this.shape = this.shapeBuf;
    this.mouth = Math.max(
      0.35,
      ((m.mouthCenter[1] - this.cy) * this.c - (m.mouthCenter[0] - this.cx) * this.s) / span
    );
    this.eyeAngle = angle;
    const clampedYaw = Math.max(-1, Math.min(1, yaw));
    const clampedPitch = Math.max(-1, Math.min(1, pitch));
    this.yaw = clampedYaw;
    this.pitch = clampedPitch;
    const lift = clampedPitch * 0.295;
    const turn = Math.abs(clampedYaw);
    this.sinX = Math.sin(TURN_RAD) * Math.sign(clampedYaw) * turn;
    this.cosX = 1 - (1 - TURN_SQUEEZE) * turn;
    this.sinY = Math.sin(lift);
    this.cosY = Math.cos(lift);
    const S = this.shape;
    this.frameTilt =
      -this.sinX *
      (S.tiltLevel + S.tiltDown * Math.max(0, -this.sinY) - S.tiltUp * Math.max(0, this.sinY));
    this.frameCosTilt = Math.cos(this.frameTilt);
    this.frameSinTilt = Math.sin(this.frameTilt);
    this.frameUp = Math.max(0, clampedPitch);
    this.frameDown = Math.max(0, -clampedPitch);
    this.frameTurned = Math.min(1, turn);
    this.frameSignYaw = Math.sign(clampedYaw);
    const pt = (clampedPitch + 1) / 2;
    this.frameEyeSway = sampleTable(EYE_SWAY, pt);
    this.frameNoseSway = sampleTable(NOSE_SWAY, pt);
    this.frameMouthSway = sampleTable(MOUTH_SWAY, pt);
    this.analytic = m.faceTurn?.hairModel === 'analytic';
    if (this.analytic) {
      this.prepareAnalytic();
    } else if (this.solid === this.analyticSolid) {
      this.solid = null;
      this.rear.prepare(0, 0, 0, 0);
    }
    this.preparePlace(m.faceTurn?.place);
  }

  /** Prepares the preallocated analytic HeadSolid + RearHair with zero per-frame allocation. */
  private prepareAnalytic(): void {
    const s = this.analyticSolid;
    const yaw = this.yaw;
    const pitch = this.pitch;
    const nod = (pitch > 0 ? s.up : s.down) * pitch;
    this.turnCos = Math.cos(s.turn * yaw);
    this.turnSin = Math.sin(s.turn * yaw);
    this.nodDrop = 1 - Math.cos(nod);
    this.nodSin = Math.sin(nod);
    this.carryYaw = s.neck * yaw;
    this.solid = s;
    this.rear.prepare(ANALYTIC_REAR_DEPTH, yaw, pitch, s.turn);
  }

  /** Rotate a canvas-space neck shift (px) into the eye-line (u, v) frame (spans). */
  setNeckShift(dxPx: number, dyPx: number): void {
    if (!this.active) {
      this.neckU = 0;
      this.neckV = 0;
      return;
    }
    this.neckU = (dxPx * this.c + dyPx * this.s) / this.size;
    this.neckV = (-dxPx * this.s + dyPx * this.c) / this.size;
  }

  /** Shift of each feature this frame (faceTurn.place), in span units: du, dv and the far eye's dv. */
  private readonly placed = {
    eyes: { du: 0, dv: 0, far: 0 },
    nose: { du: 0, dv: 0, far: 0 },
    mouth: { du: 0, dv: 0, far: 0 },
  };
  /** Shift of the near jaw corner this frame and its reach up the outline, in span units. */
  private readonly jaw = { in: 0, above: 1, out: 1 };
  private placing: FaceTurnPlace | undefined;
  /** Frame-hoisted non-`faceTurn` dome projection constants (written by the renderer). */
  simpleSpan = 72;
  simpleCosYaw = 1;
  simpleSinYaw = 0;
  simplePitch = 0;
  simpleDepth = 0;
  /** Cached face_base part for zero-lookup vertex loops (written by the renderer). */
  faceBasePart: {
    alpha?: AlphaMap | null;
    grid?: unknown;
    meta: { bounds: { x: number; y: number; w: number; h: number } };
  } | null = null;

  private frameTilt = 0;
  private frameCosTilt = 1;
  private frameSinTilt = 0;
  private frameUp = 0;
  private frameDown = 0;
  private frameTurned = 0;
  private frameSignYaw = 0;
  private frameEyeSway = 1;
  private frameNoseSway = 1;
  private frameMouthSway = 1;

  /** Canvas y at rest of the closed-mouth vertex being placed, before the mouth's own motion. */
  restY = 0;

  private preparePlace(place: FaceTurnPlace | undefined): void {
    this.placing = place;
    if (!place) return;
    const REF = 20 / 30;
    const pitch = this.pitch / REF;
    const p = Math.max(-1, Math.min(1, pitch));
    // A point standing off the turning surface travels with the sine of the turn.
    const side = Math.sin(TURN_RAD * this.yaw) / Math.sin(TURN_RAD * REF);
    const nod = Math.max(1, Math.abs(pitch));
    const evalTriple = (k: PitchTriple | undefined) =>
      k ? k[1] + ((k[2] - k[0]) / 2) * p + ((k[2] + k[0]) / 2 - k[1]) * p * p : 0;
    const placeFeature = (
      f: FaceTurnPlace['eyes'],
      out: { du: number; dv: number; far: number }
    ) => {
      let travel = side,
        keep = 1;
      if (f?.turnEnd !== undefined && Math.abs(this.yaw) > REF) {
        keep += (f.turnEnd - 1) * this.smooth((Math.abs(this.yaw) - REF) / (1 - REF));
        travel = Math.sign(this.yaw) * keep;
      }
      out.du = (evalTriple(f?.turn) * travel) / this.size;
      out.dv = f?.drop
        ? ((0 + ((f.drop[1] - f.drop[0]) / 2) * p + ((f.drop[1] + f.drop[0]) / 2) * p * p) *
            nod *
            keep) /
          this.size
        : 0;
      out.far = (evalTriple(f?.far) * Math.abs(side)) / this.size;
    };
    placeFeature(place.eyes, this.placed.eyes);
    placeFeature(place.nose, this.placed.nose);
    placeFeature(place.mouth, this.placed.mouth);
    // Past 20 degrees the corner eases off and is back at its 20 degree amount at 30: growing on
    // with the turn would fold the outline.
    const past = Math.max(0, Math.abs(this.yaw) / REF - 1);
    const tuck = past > 0 ? Math.sign(this.yaw) * (1 + past * (1 - 2 * past)) : side;
    this.jaw.in = (evalTriple(place.jaw?.turn) * tuck) / this.size;
    this.jaw.above = place.jaw ? Math.max(1e-3, evalTriple(place.jaw.above)) : 1;
    this.jaw.out = place.jaw?.hair ? Math.max(1e-3, evalTriple(place.jaw.hair.out)) : 1;
  }

  private smooth(t: number): number {
    t = Math.max(0, Math.min(1, t));
    return t * t * (3 - 2 * t);
  }

  /** Canvas position at rest of the jaw corner that a turn tucks in, when hair goes with it. */
  jawCorner(out: Float32Array): boolean {
    const jaw = this.placing?.jaw;
    if (!jaw?.hair || !this.jaw.in || !this.profile) return false;
    this.evalEdgesAt(jaw.corner);
    const u = this.yaw < 0 ? this.edgeR : this.edgeL;
    out[0] = this.cx + (u * this.c - jaw.corner * this.s) * this.size;
    out[1] = this.cy + (u * this.s + jaw.corner * this.c) * this.size;
    return true;
  }

  /** How far (canvas px, face frame) hair at u, v spans from the live jaw corner goes in with it. */
  jawTuck(u: number, v: number, out: Float32Array): void {
    const jaw = this.placing!.jaw!;
    const along = v < 0 ? -v / this.jaw.above : v / jaw.hair!.below;
    const beside = this.yaw < 0 ? u : -u;
    const w =
      (1 - this.smooth(along)) *
      (1 - this.smooth(beside > 0 ? beside / this.jaw.out : -beside / jaw.across));
    out[0] = this.jaw.in * w * this.size;
    out[1] = -Math.abs(this.jaw.in) * jaw.lift * w * this.size;
  }

  strandWeight(x: number, y: number): number {
    return this.smooth(
      ((-(x - this.cx) * this.s + (y - this.cy) * this.c) / this.size + 0.55) / 1.4
    );
  }

  project(x: number, y: number, role: RigRole, feature: boolean): void {
    if (!this.yaw && !this.pitch) {
      this.x = x;
      this.y = y;
      return;
    }
    const u = ((x - this.cx) * this.c + (y - this.cy) * this.s) / this.size;
    const v = (-(x - this.cx) * this.s + (y - this.cy) * this.c) / this.size;
    // Keep the paint on the cheek and any face overlays on the same surface.
    const faceRole = role === Role.FACE_BASE || role === Role.FACE_EXTRA || role === Role.BLUSH;
    const shell = faceRole && this.solid?.faceDepth ? this.solid : null;
    if (shell) this.projectShell(u, v, shell);
    else this.offset(u, v, role, feature);
    let du = this.du,
      dv = this.dv;
    const p = this.profile;
    if (!shell && p && this.yaw && (faceRole || role === Role.EAR)) {
      // Rotation alone slides a front-view face sideways. Reshape its outline row by
      // row into the turned silhouette and carry the interior along with each edge.
      this.evalEdgesAt(v);
      const l0 = this.edgeL,
        r0 = this.edgeR;
      const f = (v - p.top) / (p.bot - p.top);
      const yaw = this.yaw,
        w = p.width * Math.sign(yaw);
      const near = turnShift(TURN_NEAR, yaw, this.pitch, f);
      const far = turnShift(TURN_FAR, yaw, this.pitch, f);
      // Targets are relative to the same pitch without the turn.
      this.offsetLevel(l0, v, role);
      let targetL = this.du + w * (yaw > 0 ? near : far) - this.pivotU;
      this.offsetLevel(r0, v, role);
      let targetR = this.du + w * (yaw > 0 ? far : near) - this.pivotU;
      // A turn narrows a row but never folds it. At the chin tip the rows are a few
      // pixels wide, less than the measured difference between their edge shifts.
      const w0 = r0 - l0;
      const fold = 0.35 * w0 - (w0 + targetR - targetL);
      if (fold > 0) {
        targetL -= fold / 2;
        targetR += fold / 2;
      }
      this.offset(l0, v, role, false);
      const cL = targetL - this.du;
      this.offset(r0, v, role, false);
      const cR = targetR - this.du;
      // Wide rows: the edges reshape the silhouette while the middle of the face keeps
      // its rotation. Narrow rows toward the chin move as one piece between their
      // edges; otherwise the middle of the chin tip lags a few pixels behind both
      // edges and the line art there pinches into a notch.
      const t = (u - l0) / Math.max(1e-3, w0);
      let corr = cL * (1 - this.smooth(t / 0.65)) + cR * this.smooth((t - 0.35) / 0.65);
      const narrow = 1 - this.smooth((w0 / p.width - 0.25) / 0.45);
      if (narrow > 0) {
        const tu = (u - (l0 + r0) / 2) / Math.max(w0, 0.12 * p.width) + 0.5;
        corr += (cL + (cR - cL) * this.smooth(tu) - corr) * narrow;
      }
      if (!faceRole) {
        const outside = Math.max(l0 - u, u - r0, 0);
        corr *= (1 - this.smooth(outside / 0.6)) * (1 - this.smooth((v - p.bot) / 0.5));
      }
      du += corr;
    }
    if (
      !shell &&
      this.crownUp &&
      this.pitch > 0 &&
      (role === Role.FACE_BASE || role === Role.FACE_EXTRA)
    )
      du += this.foreheadUnderHair(u, v, du);
    if (feature && p && this.yaw && this.shape.eyeInside && !this.eyesFree && isEyeRole(role))
      du += this.eyeInsideShift(u, u + du, role);
    // Whole-piece placement comes last, so it changes no feature's shape. The hair keeps clear
    // of the eyes where the projection has them (eyesFree), so it does not follow.
    if (this.placing && feature && !this.eyesFree) {
      const eye = isEyeRole(role);
      const move = eye
        ? this.placed.eyes
        : role === Role.NOSE ||
            (role === Role.MOUTH_CLOSED && this.restY < (this.placing.nose?.lineAbove ?? -Infinity))
          ? this.placed.nose
          : isMouthRole(role)
            ? this.placed.mouth
            : null;
      if (move) {
        du += move.du;
        dv += move.dv + (eye && u * this.yaw > 0 ? move.far : 0);
      }
    }
    const jaw = role === Role.FACE_BASE ? this.placing?.jaw : undefined;
    if (jaw && this.jaw.in && p) {
      const along =
        v < jaw.corner ? (jaw.corner - v) / this.jaw.above : (v - jaw.corner) / jaw.below;
      if (along < 1) {
        this.evalEdgesAt(v);
        const inside = Math.max(0, this.yaw < 0 ? this.edgeR - u : u - this.edgeL);
        const w = (1 - this.smooth(along)) * (1 - this.smooth(inside / jaw.across));
        du += this.jaw.in * w;
        dv -= Math.abs(this.jaw.in) * jaw.lift * w;
      }
    }
    const skin = role === Role.FACE_BASE ? this.placing?.nose?.skin : undefined;
    if (skin) {
      const w = this.smooth(1.4 * (1 - Math.hypot(x - skin[0], y - skin[1]) / skin[2]));
      du += this.placed.nose.du * w;
      dv += this.placed.nose.dv * w;
    }
    this.x = x + (du * this.c - dv * this.s) * this.size;
    this.y = y + (du * this.s + dv * this.c) * this.size;
    if (this.fairing && this.fair.active) {
      this.fair.read(u, v, this.x - x, this.y - y, this.fairOut);
      this.x += this.fairOut[0];
      this.y += this.fairOut[1];
    }
  }

  /**
   * Looking up while turned, the hair keeps most of its level turn (crownUp), so the forehead
   * goes along under it: at the top with the crown, above the brows with the fringe. Otherwise
   * it shows behind the crown on the near side and ends short of the fringe on the far side.
   */
  private foreheadUnderHair(u: number, v: number, du: number): number {
    const w =
      this.smooth((FOREHEAD_FOLLOW_V - v) / 1) *
      Math.min(1, this.pitch) *
      Math.min(1, Math.abs(this.yaw));
    if (w <= 0) return 0;
    const out = this.hair;
    hairKeyformOffset(
      HAIR_KEYFORMS.side,
      0,
      v,
      this.yaw,
      this.pitch,
      out,
      false,
      false,
      this.crownUp
    );
    const crown = out.du;
    hairKeyformOffset(
      HAIR_KEYFORMS.bangs,
      u,
      v,
      this.yaw,
      this.pitch,
      out,
      false,
      true,
      FRINGE_UP_TURN
    );
    const fringe = this.smooth((v + 1.5) / 0.8);
    return (crown + (out.du - crown) * fringe - this.neckU - du) * w;
  }

  /** Meet the crown at the hairline without applying the neck translation twice. */
  private projectShell(u: number, v: number, solid: HeadSolid): void {
    const face = this.cheeks;
    face.offset(u, v);
    this.du = face.du - this.neckU;
    this.dv = face.dv;
    if (face.crown > 0) {
      this.solidOffset(solid, u, v, NaN);
      this.du += (this.hair.du - this.neckU - this.du) * face.crown;
      this.dv += (this.hair.dv - this.neckV - this.dv) * face.crown;
    }
  }

  /** Where the face's outline on the far side of the turn stands at live height v (span units). */
  private farEdgeAt(v: number): number {
    const p = this.profile!,
      yaw = this.yaw;
    let row = v,
      at = 0;
    for (let i = 0; i < 4; i++) {
      this.evalEdgesAt(row);
      const e = yaw > 0 ? this.edgeR : this.edgeL;
      if (this.solid?.faceDepth) {
        this.projectShell(e, row, this.solid);
        at = e + this.du;
        row += v - (row + this.dv);
        continue;
      }
      const far = turnShift(TURN_FAR, yaw, this.pitch, (row - p.top) / (p.bot - p.top));
      this.offsetLevel(e, row, Role.FACE_BASE);
      at = e + this.du + p.width * Math.sign(yaw) * far - this.pivotU;
      this.offset(e, row, Role.FACE_BASE, false);
      row += v - (row + this.dv);
    }
    return at;
  }

  /**
   * How far a point of the far eye moves back toward the nose so that the eye ends nearer the
   * face's outline. The whole eye narrows by one share about its inner corner, measured once at
   * the height of its corners: a share that varied over the eye would dent its round shape.
   */
  private eyeInsideShift(u: number, lu: number, role: RigRole): number {
    const dir = Math.sign(this.yaw);
    const ends = this.eyeEnds?.[dir > 0 ? 1 : 0];
    if (!ends || u * dir <= 0) return 0;
    const cached = this.solid?.faceDepth ? this.eyeFit[followsGaze(role) ? 1 : 0] : null;
    if (cached && !Number.isNaN(cached.amount)) return -(lu - cached.inner) * cached.amount;
    const [[xi, yi], [xo, yo]] = ends;
    const ui = ((xi - this.cx) * this.c + (yi - this.cy) * this.s) / this.size;
    const uo = ((xo - this.cx) * this.c + (yo - this.cy) * this.s) / this.size;
    const vo = (-(xo - this.cx) * this.s + (yo - this.cy) * this.c) / this.size;
    this.offset(ui, vo, role, true);
    const inner = ui + this.du;
    this.offset(uo, vo, role, true);
    const span = (uo + this.du - inner) * dir;
    const room = (this.farEdgeAt(vo + this.dv) - inner) * dir - EYE_INSIDE_MARGIN;
    const cut = span < 1e-3 || room >= span ? 0 : 1 - Math.max(0.3, room / span);
    if (!cached) {
      return -(lu - inner) * cut * this.shape.eyeInside * this.smooth(Math.abs(this.yaw) / 0.3);
    }
    cached.inner = inner;
    cached.amount = cut * this.shape.eyeInside * this.smooth(Math.abs(this.yaw) / 0.3);
    return -(lu - inner) * cached.amount;
  }

  /** offset() for the same pitch with the head facing forward. */
  private offsetLevel(u: number, v: number, role: RigRole): void {
    const {
      sinX,
      cosX,
      yaw,
      turnCos,
      turnSin,
      carryYaw,
      frameTilt,
      frameCosTilt,
      frameSinTilt,
      frameTurned,
      frameSignYaw,
    } = this;
    this.sinX = 0;
    this.cosX = 1;
    this.yaw = 0;
    this.turnCos = 1;
    this.turnSin = 0;
    this.carryYaw = 0;
    this.frameTilt = 0;
    this.frameCosTilt = 1;
    this.frameSinTilt = 0;
    this.frameTurned = 0;
    this.frameSignYaw = 0;
    this.offset(u, v, role, false);
    this.sinX = sinX;
    this.cosX = cosX;
    this.yaw = yaw;
    this.turnCos = turnCos;
    this.turnSin = turnSin;
    this.carryYaw = carryYaw;
    this.frameTilt = frameTilt;
    this.frameCosTilt = frameCosTilt;
    this.frameSinTilt = frameSinTilt;
    this.frameTurned = frameTurned;
    this.frameSignYaw = frameSignYaw;
  }

  /** Unified fold-free analytic `(u, v, z)` projection for all head-attached hair/headwear roles. */
  private analyticOffset(u: number, v: number, role: RigRole, kind: HairKind | null): void {
    const s = this.analyticSolid;
    const anchored = !Number.isNaN(this.anchorU);
    if (anchored) {
      u = this.anchorU;
      v = this.anchorV;
    }
    const h = Math.max(0, s.v - v);
    if (role === Role.BUTTERFLY) {
      const z = !Number.isNaN(this.anchorDepth)
        ? this.anchorDepth
        : -0.22 * rimDepth((u - s.u) / s.a, h / s.b);
      this.solidOffset(s, u, v, z);
      this.du = this.hair.du - this.neckU;
      this.dv = this.hair.dv - this.neckV + this.foreheadDrop(v);
      if (this.shape.pitchExtra) this.dv += this.pitchTurn(v, z);
      return;
    }
    if (
      anchored ||
      role === Role.CAT_EAR ||
      role === Role.HEAD_FIN ||
      role === Role.AHOGE ||
      role === Role.MAID_HEADDRESS ||
      role === Role.PROP_HEAD
    ) {
      const z =
        anchored && !Number.isNaN(this.anchorDepth)
          ? this.anchorDepth
          : s.d * frontDepth((u - s.u) / s.a, h / s.b, s.hairRoundness);
      this.solidOffset(s, u, v, z);
      this.du = this.hair.du - this.neckU;
      this.dv = this.hair.dv - this.neckV + this.foreheadDrop(v);
      if (this.shape.pitchExtra) {
        this.dv += this.pitchTurn(Math.min(v, 0.6), 0.6 * this.smooth((v + 1.6) / 1.2));
      }
      return;
    }
    const vJaw = 0.85 * this.chin;
    if (role === Role.HAIR_BANGS || role === Role.HAIR_SIDE) {
      const z = s.d * frontDepth((u - s.u) / s.a, h / s.b, s.hairRoundness);
      this.solidOffset(s, u, v, z);
      const below = Math.max(0, v - vJaw);
      const w =
        below > 0 ? 1 / (1 + (below / ANALYTIC_FRONT_DECAY) * (below / ANALYTIC_FRONT_DECAY)) : 1;
      const S = this.shape;
      const ru = u;
      const rv = v + 0.35;
      const cr = this.frameCosTilt;
      const sr = this.frameSinTilt;
      const rollDu = (ru * (cr - 1) - rv * sr) * w;
      const rollDv = (ru * sr + rv * (cr - 1)) * w;
      this.du = this.hair.du * w + rollDu - this.neckU;
      this.dv = this.hair.dv * w + rollDv - this.neckV;
      if (kind === 'side' && S.sideHairNear) {
        const nearSide = this.smooth((-u * Math.sign(this.yaw) - 0.2) / 0.4);
        this.du -= S.sideHairNear * this.yaw * nearSide * w;
      }
      this.dv += this.foreheadDrop(v);
      if (S.pitchExtra) {
        const front = role === Role.HAIR_BANGS ? 0.6 * this.smooth((v + 1.6) / 1.2) : 0.15;
        this.dv += this.pitchTurn(Math.min(v, 0.6), front) * w;
      }
      return;
    }
    // BACK_HAIR_WARP, HAIR_BACK_STRAND, un-swung TWINTAIL:
    // Blend crown solidOffset(rear rimDepth) (v <= -0.1) into RearHair.offset(u, v) (v >= 0.4)
    // via smoothstep01(-0.1, 0.4, v) so depth and carryYaw transition C^1-smoothly with zero jump.
    const t = smoothstep01(ANALYTIC_CROWN_BLEND_TOP, ANALYTIC_CROWN_BLEND_BOT, v);
    let du = 0;
    let dv = 0;
    if (t < 1) {
      const z = -ANALYTIC_REAR_DEPTH * rimDepth((u - s.u) / s.a, h / s.b);
      this.solidOffset(s, u, v, z);
      du = this.hair.du;
      dv = this.hair.dv;
    }
    if (t > 0) {
      this.rear.offset(u, v, this.rearBuf);
      if (t >= 1) {
        du = this.rearBuf.du;
        dv = this.rearBuf.dv;
      } else {
        du += (this.rearBuf.du - du) * t;
        dv += (this.rearBuf.dv - dv) * t;
      }
    }
    const below = Math.max(0, v - vJaw);
    const w =
      below > 0 ? 1 / (1 + (below / ANALYTIC_BACK_DECAY) * (below / ANALYTIC_BACK_DECAY)) : 1;
    this.du = du * w - this.neckU;
    this.dv = dv * w - this.neckV + this.foreheadDrop(v);
    if (this.shape.pitchExtra) {
      this.dv += this.pitchTurn(Math.min(v, 0.6), -0.15) * w;
    }
  }

  private offset(u: number, v: number, role: RigRole, feature: boolean): void {
    const kind = hairKindOf(role);
    if (
      this.analytic &&
      this.solid === this.analyticSolid &&
      (kind !== null || role === Role.BUTTERFLY || !Number.isNaN(this.anchorU))
    ) {
      this.analyticOffset(u, v, role, kind);
      return;
    }
    if (kind) {
      const anchored = !Number.isNaN(this.anchorU);
      if (anchored) {
        u = this.anchorU;
        v = this.anchorV;
      }
      // Offsets are measured on the canvas; the neck has already carried the head. An anchored
      // part stands on the edge of the crown: its band runs down the side of the head, so
      // turning it with the middle of the crown would swing that band out past the fringe.
      const onShell = this.solid && (this.round || (anchored && !this.anchorLimb));
      if (onShell && this.solid) {
        this.solidOffset(this.solid, u, v, anchored ? this.anchorDepth : NaN);
      } else if (kind === 'back' && this.rear.active) {
        this.rear.offset(u, v, this.hair);
      } else {
        hairKeyformOffset(
          HAIR_KEYFORMS[kind],
          u,
          v,
          this.yaw,
          this.pitch,
          this.hair,
          anchored && this.anchorLimb,
          this.round && !anchored,
          !this.crownUp
            ? 0
            : anchored
              ? this.anchorLimb
                ? 0
                : this.crownUp
              : this.round
                ? FRINGE_UP_TURN
                : kind === 'back' || this.outline
                  ? this.crownUp
                  : 0,
          this.outline && this.rear.active
        );
      }
      if (!onShell && this.solid && this.outline) {
        // The back hair's rim lies behind the surface: half way between it and the head's outline.
        const { du, dv } = this.hair;
        this.solidOffset(this.solid, u, v, NaN);
        const rimU = (this.hair.du + du) / 2,
          rimV = (this.hair.dv + dv) / 2;
        this.hair.du = rimU;
        this.hair.dv = rimV;
        const hat = this.solid.hat;
        const w = hat ? 0.6 * smoothstep01(0.2, 0.85, (this.solid.v - v) / this.solid.b) : 0;
        if (hat && w > 0) {
          // Up under the hat the rim is the crown the hat sits on, and the two go together.
          this.solidOffset(this.solid, u, v, hat.depth);
          this.hair.du = rimU + (this.hair.du - rimU) * w;
          this.hair.dv = rimV + (this.hair.dv - rimV) * w;
        }
        if (this.behind) {
          // Facing forward it hides behind the outline and nods with it; as the head turns it
          // goes round the axis on the far side, so it comes out where the outline moves in.
          const a = Math.min(1, Math.abs(this.yaw));
          const rimDu = this.hair.du,
            rimDv = this.hair.dv;
          this.solidOffset(this.solid, u, v, -this.solid.back);
          this.hair.du = rimDu + (this.hair.du - rimDu) * this.solid.rearGain;
          this.hair.dv = rimDv + (this.hair.dv - rimDv) * a * BEHIND_NOD;
        }
      }
      this.du = this.hair.du - this.neckU;
      this.dv = this.hair.dv - this.neckV;
      if (role === Role.HAIR_BANGS && !anchored && !this.round) {
        // The fringe hangs in front of the eyes, so over them it travels further than they
        // do; at the crown it stays with the skull (rigging spec §5.1-1). Over the far eye
        // it already leads, so the extra goes to the near side only, which also widens
        // there as the near side of a turned head should (§5.1-2) and keeps the far eye
        // in view (§1-1).
        const front = this.smooth((v + 1.15) / 1.05);
        const nearSide = this.smooth((0.25 - u * Math.sign(this.yaw)) / 0.7);
        // Past the middle of the near eye the strands lie over its lashes: there the
        // see-through fringe keeps pace with the eye (spec §13), so the lead fades out.
        const overLashes = this.smooth((Math.abs(u) - 0.4) / 0.3);
        this.du += BANGS_LEAD_X * this.yaw * front * nearSide * (1 - overLashes);
        this.dv += BANGS_LEAD_Y * this.pitch * front;
      }
      if (kind === 'side' && this.shape.sideHairNear) {
        // Side hair hangs at the side of the head, so on a turn it keeps with the face's
        // edge there instead of sliding across the near cheek.
        const nearSide = this.smooth((-u * Math.sign(this.yaw) - 0.2) / 0.4);
        this.du -= this.shape.sideHairNear * this.yaw * nearSide;
      }
      this.dv += this.foreheadDrop(v);
      if (this.shape.pitchExtra) {
        // The crown sits near the nod axis and barely moves; the fringe in front of the
        // face swings with it. Hanging lengths below the jaw move rigidly with their root.
        const front =
          kind === 'bangs' || kind === 'headwear'
            ? 0.6 * this.smooth((v + 1.6) / 1.2)
            : kind === 'side'
              ? 0.15
              : -0.15;
        this.dv += this.pitchTurn(Math.min(v, 0.6), front);
      }
      return;
    }
    if (role === Role.BUTTERFLY) {
      // Hair ornament behind the skull: moves opposite the turn (never the forward z=+0.39 face shell).
      if (this.rear.active) {
        this.rear.offset(u, v, this.hair);
        this.du = this.hair.du - this.neckU;
        this.dv = this.hair.dv - this.neckV;
        return;
      }
      const z = -0.22;
      const h = Math.max(-1.5, Math.min(1.5, v + 0.34));
      const dz = z * this.cosY;
      const tilt = this.frameTilt;
      this.du = dz * this.sinX - this.neckU;
      this.dv =
        h * (this.cosY - 1) * 0.65 -
        z * this.sinY +
        tilt * u * 0.74 +
        this.foreheadDrop(v) -
        this.neckV;
      if (this.shape.pitchExtra) this.dv += this.pitchTurn(v, z);
      return;
    }
    const cap = 1 - this.smooth((v + 1.0) / 0.85);
    const side = Math.min(1.24, Math.abs(u));
    const rim = this.smooth((side - 0.56) / 0.53);
    const jaw = this.smooth((v - 0.18) / 0.83);
    const shell = 0.32 - 0.12 * side * side;
    const temple = 0.28 + 0.06 * jaw;
    const cheek = temple + (1 - rim) * (0.43 - 0.28 * jaw);
    let z = temple;
    let curvature = 0;
    if (feature || role === Role.BLUSH) {
      const lipsZ = isMouthRole(role);
      z = 0.83 - 0.42 * side * side - 0.12 * jaw + (role === Role.NOSE ? 0.12 : lipsZ ? 0.07 : 0);
      curvature = 1;
    } else if (role === Role.FACE_BASE || role === Role.FACE_EXTRA) {
      z = cheek;
      curvature = 0.6;
    } else if (role === Role.EAR) {
      z = cheek;
    } else {
      z = 0.39;
    }
    z += (shell - z) * cap;
    // Rotate around the skull, retaining volume at the silhouette.
    const h = v + 0.34;
    const dz = z * this.cosY + h * this.sinY * 0.24;
    // Painted features foreshorten as a whole; only the face silhouette keeps its rim.
    const flatten =
      feature || role === Role.BLUSH ? 1 : 0.42 + 0.58 * curvature * (1 - rim) * (1 - cap);
    let du = u * (this.cosX - 1) * flatten + dz * this.sinX + this.pivotU;
    // Lean of the face's horizontal lines; positive lowers the side toward +u.
    const S = this.shape;
    const tilt = this.frameTilt;
    let dv = h * (this.cosY - 1) * 0.65 - z * this.sinY + tilt * u * 0.74;
    // Correct the silhouette separately from the rotation of the visible features.
    const up = this.frameUp,
      down = this.frameDown;
    const depth = this.chin;
    const lower = this.smooth((v / depth - 0.25) / 0.73);
    const turn = this.yaw;
    const cross = tilt * u;
    // Looking up while turned, the jaw is seen from below as a shallow flat curve:
    // the chin lifts instead of sliding down toward the turn.
    const a = this.frameTurned;
    const chinLift = depth * up * a * (1.6 - 0.6 * a) * lower;
    if (feature || role === Role.BLUSH) {
      const nose = role === Role.NOSE;
      const lips = isMouthRole(role);
      if (feature) {
        const sway = nose ? this.frameNoseSway : lips ? this.frameMouthSway : this.frameEyeSway;
        du += dz * this.sinX * (sway - 1);
      }
      const center = lips ? this.mouth : nose ? this.mouth * 0.5 : 0;
      // The eyes keep their opening looking up and narrow looking down, as the lids close
      // over the eyeball; the rest of the face foreshortens both ways. Turned, the far eye
      // narrows looking up and keeps more of its opening looking down than the near one.
      const eye = isEyeRole(role);
      const farEye = this.smooth((u * this.frameSignYaw + 0.2) / 0.4);
      const turned = this.frameTurned;
      const eyeOpen =
        EYE_OPEN_UP * up +
        EYE_OPEN_DOWN * down +
        turned *
          (farEye * (EYE_FAR_UP * up - EYE_FAR_DOWN * down) + (1 - farEye) * EYE_NEAR_DOWN * down);
      const foreshorten = (v - center) * (eye ? eyeOpen : 0.11 * up * up + 0.095 * down * down);
      // Preserve the contour of each eye; arc the entire eye line around the skull.
      const arc = Math.min(1, side * side);
      const rise = nose ? 0.16 : lips ? 0.145 : 0.125;
      const fall = nose ? 0.23 : lips ? 0.2 : 0.225;
      dv =
        depth * ((fall - 0.066 * S.bow * arc) * down - (rise - 0.095 * S.bow * arc) * up) -
        foreshorten +
        cross -
        0.07 * chinLift;
      if (this.solid?.faceDepth) {
        // Keep the projected bridge clear of the far eye as the head tips back.
        if (nose) du -= turn * (0.012 + 0.074 * up * up);
        // Match the projected nose-to-chin line across the entire XY range.
        // Move every mouth layer together so opening the lips adds no drift.
        if (lips) {
          du -= turn * (0.005 + 0.071 * up + 0.036 * up * up + 0.011 * down - 0.027 * down * down);
          dv += 0.028 * up * up - 0.008 * down * down;
        }
        if (eye || role === Role.BROW) du += turn * 0.031 * up;
      }
      if (eye && this.solid?.faceDepth) {
        // Rotate within the eye socket. Keep the height difference between sockets,
        // but do not apply the full cross-face shear to the shape of the iris.
        const anchor = Math.sign(u) * 0.5;
        const rotation = tilt * 0.55;
        dv += (u - anchor) * (rotation * (this.cosX - 0.4 * farEye * turned) - tilt);
        du -= rotation * v;
      }
      if (followsGaze(role)) {
        dv += depth * (0.022 * down - 0.012 * up);
      }
      du += turn * (nose ? 0.058 : lips ? 0.04 : 0.01);
      du -= u * (0.035 * up * up + 0.018 * down * down);
      if (eye && S.farEye) {
        // Anime keeps the far eye at about 0.7 of the near one: it widens about its own
        // center instead of foreshortening with the skull.
        // Looking up the far eye already keeps more of its width, looking down less.
        du += (u - Math.sign(u) * 0.5) * S.farEye * turned * farEye * (1 - 0.57 * up + 0.15 * down);
      }
      if (eye && S.eyeArch) {
        // Each eye wraps around the eyeball: looking up its lids arch into an n with the
        // corners dropping, looking down they flatten toward a U.
        const l = Math.max(-1.4, Math.min(1.4, (Math.abs(u) - 0.5) / 0.22));
        dv += depth * S.eyeArch * (up - 0.5 * down) * l * l;
      }
      if (eye && S.eyeLidDown) {
        // Looking down the upper lid comes down over the eyeball while the lower lid stays,
        // so the eye reads half closed instead of a squashed copy of the front view.
        const iris = followsGaze(role);
        dv += iris ? depth * 0.07 * S.eyeLidDown * down : -(v - 0.16) * S.eyeLidDown * down;
      }
      if (lips && S.mouthDown) {
        // Looking down the mouth closes on the nose while the chin keeps its volume.
        dv -= S.mouthDown * down;
      }
      if (lips && S.mouthBow) {
        // Looking up the mouth bows into an n with the other cross lines, down into a U.
        const t = Math.min(1, (u * u) / 0.04);
        dv += S.mouthBow * (up - down) * t;
      }
    } else if (role === Role.FACE_BASE || role === Role.FACE_EXTRA || role === Role.EAR) {
      const cheekBand = this.smooth((v / depth + 0.26) / 0.7);
      const contour = this.smooth((v / depth - 0.55) / 0.45);
      const faceWeight =
        (1 - cap) *
        (1 - this.smooth((side - 1.06) / 0.34)) *
        (1 - this.smooth((v / depth - 0.96) / 0.42));
      // Looking up, the chin stays nearly put while the features rise, so the
      // mouth-to-chin span opens.
      const jawY =
        depth * (down * (0.17 - 0.115 * lower) - up * (0.2 - 0.235 * lower)) * (1 - 0.8 * rim) +
        (this.sinY > 0 ? cross * (1 - lower) : cross * (1 - 0.6 * lower)) -
        0.09 * chinLift;
      dv += faceWeight * (jawY - dv);
      // Looking up shows the underside of the jaw: from the cheeks down, the face rounds
      // out from a V into a U. Kept narrow there, it reads as a face looking down.
      const eyeBand =
        this.smooth((v / depth + 0.45) / 0.45) * (1 - this.smooth((v / depth - 0.3) / 0.4));
      const underJaw = this.smooth((v / depth - 0.2) / 0.45);
      du +=
        faceWeight *
        (u *
          (0.085 * up * eyeBand +
            0.145 * up * underJaw +
            0.06 * up * contour -
            0.035 * down * cheekBand) +
          turn * (0.14 * contour - 0.038 * rim));
      // Far side of a turned face: the cheek under the eye tucks in toward the
      // cheekbone while the temple above it stays out, so the contour breaks.
      const far = this.smooth((u * Math.sign(turn) - 0.45) / 0.5);
      const under =
        this.smooth((v / depth - 0.05) / 0.3) * (1 - this.smooth((v / depth - 0.62) / 0.3));
      du -=
        faceWeight *
        turn *
        far *
        (0.075 * under - 0.03 * (1 - this.smooth((v / depth + 0.1) / 0.3)));
    }
    if (role === Role.EAR) {
      // The ears sit behind the axis the head nods about: looking down they rise a little
      // while the face drops, looking up they sink (rigging spec §5.2).
      dv = depth * EAR_PITCH * (up - down) + cross * 0.74;
    }
    if (role === Role.FACE_BASE || role === Role.FACE_EXTRA) {
      // The top of the forehead lies under the fringe: it goes where the fringe goes,
      // so it never shows past the crown.
      const under = this.smooth((-0.95 - v) / 0.65);
      if (under > 0) {
        if (this.analytic && this.solid === this.analyticSolid) {
          const s = this.analyticSolid;
          const fh = Math.max(0, s.v - v);
          const zFront = s.d * frontDepth((u - s.u) / s.a, fh / s.b, s.hairRoundness);
          this.solidOffset(s, u, v, zFront);
          const cr = this.frameCosTilt;
          const sr = this.frameSinTilt;
          const rv = v + 0.35;
          const fDu = this.hair.du + (u * (cr - 1) - rv * sr) - this.neckU;
          const fDv = this.hair.dv + (u * sr + rv * (cr - 1)) - this.neckV;
          du += (fDu - du) * under;
          dv += (fDv - dv) * under;
        } else {
          hairKeyformOffset(HAIR_KEYFORMS.bangs, u, v, this.yaw, this.pitch, this.hair);
          du += (this.hair.du - this.neckU - du) * under;
          dv += (this.hair.dv - this.neckV - dv) * under;
        }
      }
    }
    if (this.shape.lowerDown && v > 0.1 && role !== Role.EAR) {
      // Looking down the lower face foreshortens: the nose closes on the mouth, the chin shrinks.
      dv -= this.shape.lowerDown * Math.max(0, -this.pitch) * (v - 0.1);
    }
    dv += this.foreheadDrop(v);
    if (this.shape.pitchExtra) dv += this.pitchTurn(v, role === Role.EAR ? -0.1 : z);
    this.du = du;
    this.dv = dv;
  }

  /**
   * Extra nod about an axis behind the face at ear height (faceTurn.shape.pitchExtra):
   * points far in front of the axis (the face) travel much further than the crown.
   */
  private pitchTurn(v: number, z: number): number {
    const e =
      (this.pitch < 0
        ? this.shape.pitchExtraDown || this.shape.pitchExtra
        : this.shape.pitchExtra) * this.pitch;
    return (v - 0.3) * (Math.cos(e) - 1) - (z + 0.3) * Math.sin(e);
  }

  /** Looking up, the forehead and crown sink toward the eye line (shape.foreheadUp). */
  private foreheadDrop(v: number): number {
    const k = this.shape.foreheadUp;
    return k ? k * Math.max(0, this.pitch) * Math.max(0, -v - 0.4) : 0;
  }
}

/** The head's shadow on silver-grey back hair: a cool, nearly neutral grey. */
/** Share of its own nod the back of the head takes: the neck and the hat hold it near the crown. */
const BEHIND_NOD = 0.5;

export function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0 || 1e-6)));
  return t * t * (3 - 2 * t);
}
