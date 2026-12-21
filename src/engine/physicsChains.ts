/**
 * Pendulum chains as data (rig.json `physics.chains`).
 *
 * Each chain is a few coupled pendulum segments (`nodes`, root first) driven by two kinds of
 * input, like the two input types of a rigging course:
 * - `angle`: a static pull (gravity, tilt). The chain settles leaning that way and stays.
 * - `move`: how fast a parameter changes. The chain swings and comes back to centre.
 * Weights are per one full parameter range: an `angle` term adds (value - center) / range *
 * weight; a `move` term adds (change per second) / range * weight. `outputs` say which
 * physics parameter each segment drives.
 *
 * DEFAULT_PHYSICS_CHAINS reproduce the engine's built-in hair/cloth/eye chains and are used when
 * a rig has no `physics` section.
 */
import { PARAM_DEFINITIONS, type ParamId } from '../types/live2d.ts';

/** Built-in signals a chain may read besides parameters. */
export const PHYSICS_SIGNALS = [
  /** Ambient breeze so hair never freezes completely (two slow sines). */
  'breeze1',
  'breeze2',
  /** Slow S-wave with breathing, for tails floating in water. */
  'aquatic',
  /** Device gravity / shake (gyro mode), clamped. */
  'gravityX',
  'gravityY',
  'shakeX',
  'shakeY',
] as const;
export type PhysicsSignal = (typeof PHYSICS_SIGNALS)[number];

export interface PhysicsTerm {
  /** Parameter to read (exactly one of param / signal). */
  readonly param?: string;
  readonly signal?: PhysicsSignal;
  readonly weight: number;
  /** `angle` terms: value treated as rest (default: the parameter's default). */
  readonly center?: number;
  /** `move` terms: clamp the normalized speed to +-clamp before weighting. */
  readonly clamp?: number;
  /** `move` terms: use the speed's magnitude (both directions push the same way). */
  readonly abs?: boolean;
}

export interface PhysicsNode {
  /** Longer = slower, wider swing. */
  readonly length: number;
  /** How strongly it reacts to the move input and to the segment above. */
  readonly reaction: number;
  /** How fast a swing dies out. */
  readonly damping: number;
  /** How hard it is pulled back toward the segment above. */
  readonly stiffness: number;
  /** Output multiplier. */
  readonly scale: number;
}

export interface PhysicsOutput {
  readonly param: string;
  /** Segment index (0 = root). */
  readonly node: number;
  /** Optional extra clamp of the written value. */
  readonly clamp?: number;
}

type PhysicsIntensity = 'none' | 'cloth' | 'jelly' | 'ear';

export interface PhysicsChainSpec {
  readonly id: string;
  readonly nodes: readonly PhysicsNode[];
  readonly angle: readonly PhysicsTerm[];
  readonly move: readonly PhysicsTerm[];
  /** 'user': the user's hair stiffness/damping sliders scale this chain; 'fixed': they do not. */
  readonly springs: 'user' | 'fixed';
  /** Extra stiffness / damping multipliers for this chain. */
  readonly stiffness: number;
  readonly damping: number;
  /** Which user intensity slider scales both inputs. */
  readonly intensity: PhysicsIntensity;
  /** 'hair': the character pack's render.hairPhysics tuning also applies (legacy packs). */
  readonly tuning?: 'hair';
  /** Cap on the move input (after weights): tracking spikes or extreme values cannot fling it. */
  readonly limit?: number;
  /** Overall strength 0..1 of this chain's outputs (default 1). */
  readonly mix?: number;
  readonly outputs: readonly PhysicsOutput[];
}

const RANGE = new Map<string, number>(
  PARAM_DEFINITIONS.map((d) => [d.id, Math.max(Math.abs(d.min), Math.abs(d.max)) || 1])
);
const DEFAULT_VALUE = new Map<string, number>(PARAM_DEFINITIONS.map((d) => [d.id, d.defaultValue]));

/** Full range used to normalize a parameter (max |min|, |max|). */
export function physicsParamRange(param: string): number {
  return RANGE.get(param) ?? 1;
}
export function physicsParamCenter(param: string): number {
  return DEFAULT_VALUE.get(param) ?? 0;
}

// Default-table helpers: coefficients are per raw parameter unit (or per raw unit per second),
// converted to per-full-range weights.
const a = (param: ParamId, perUnit: number, center?: number): PhysicsTerm => ({
  param,
  weight: perUnit * physicsParamRange(param),
  ...(center !== undefined ? { center } : {}),
});
const m = (
  param: ParamId,
  perUnitPerSec: number,
  opts: { clamp?: number; abs?: boolean } = {}
): PhysicsTerm => ({
  param,
  weight: perUnitPerSec * physicsParamRange(param),
  ...opts,
});
const s = (signal: PhysicsSignal, weight: number): PhysicsTerm => ({ signal, weight });
const node = (
  length: number,
  reaction: number,
  damping: number,
  stiffness: number,
  scale: number
): PhysicsNode => ({
  length,
  reaction,
  damping,
  stiffness,
  scale,
});

/** Head gravity tilt: AngleZ, BodyAngleZ and device gravity, times k. */
const headTilt = (k: number): PhysicsTerm[] => [
  a('ParamAngleZ', (0.72 / 30) * k),
  a('ParamBodyAngleZ', (0.35 / 15) * k),
  s('gravityX', 0.72 * k),
];
/** Hair impulse from head/body motion and shake, times k. */
const hairMove = (k: number): PhysicsTerm[] => [
  m('ParamAngleX', -0.017 * 16 * k),
  m('ParamAngleZ', -0.025 * 16 * k),
  m('ParamBodyAngleZ', -0.032 * 16 * k),
  m('ParamBodyPosX', -7.5 * k, { clamp: 8 }),
  s('shakeX', -14 * k),
];
/** Body gravity tilt for cloth, times k. */
const bodyTilt = (k: number): PhysicsTerm[] => [
  a('ParamBodyAngleZ', (0.52 / 12) * k),
  a('ParamBodyAngleX', (-0.25 / 15) * k),
  s('gravityX', 0.68 * k),
];
/** Cloth impulse, times k. */
const clothMove = (k: number): PhysicsTerm[] => [
  m('ParamBodyAngleX', -0.042 * 18 * k),
  m('ParamBodyAngleZ', -0.055 * 18 * k),
  m('ParamAngleX', -0.008 * 18 * k),
  m('ParamBodyPosX', -9.5 * k, { clamp: 8 }),
  s('shakeX', -16 * k),
];

export const DEFAULT_PHYSICS_CHAINS: readonly PhysicsChainSpec[] = [
  {
    id: 'hair_front',
    nodes: [node(0.8, 0.95, 6.4, 52, 1.0)],
    angle: [...headTilt(0.68), s('breeze1', 0.75)],
    move: hairMove(0.85),
    springs: 'user',
    stiffness: 1,
    damping: 1,
    intensity: 'none',
    tuning: 'hair',
    outputs: [{ param: 'ParamHairFront', node: 0 }],
  },
  {
    id: 'hair_side',
    nodes: [node(0.95, 1.0, 5.5, 46, 0.85), node(1.25, 1.15, 4.4, 36, 1.15)],
    angle: [...headTilt(1), s('breeze1', 1)],
    move: hairMove(1.15),
    springs: 'user',
    stiffness: 1,
    damping: 1,
    intensity: 'none',
    tuning: 'hair',
    outputs: [
      { param: 'ParamHairSide1', node: 0 },
      { param: 'ParamHairSide2', node: 1 },
    ],
  },
  {
    id: 'hair_back',
    nodes: [node(1.15, 0.92, 5.0, 38, 0.85), node(1.45, 1.1, 4.0, 30, 1.15)],
    angle: [...headTilt(0.92), a('ParamAngleX', -0.25 / 30), s('breeze2', 1)],
    move: hairMove(0.95),
    springs: 'user',
    stiffness: 1,
    damping: 1,
    intensity: 'none',
    tuning: 'hair',
    outputs: [
      { param: 'ParamHairBack1', node: 0 },
      { param: 'ParamHairBack2', node: 1 },
    ],
  },
  {
    // Perks up when she smiles or her eyes sparkle.
    id: 'ahoge',
    nodes: [node(0.65, 1.45, 3.6, 68, 1.15)],
    angle: [
      ...headTilt(0.85),
      s('breeze1', 1.6),
      a('ParamEyeLSmile', 0.1),
      a('ParamEyeRSmile', 0.1),
      a('ParamEyeStarry', 0.28),
    ],
    move: [
      m('ParamAngleX', -0.024 * 18),
      m('ParamAngleZ', -0.038 * 18),
      m('ParamAngleY', 0.022 * 18),
      m('ParamBodyPosX', -9.0, { clamp: 8 }),
      m('ParamBodyPosY', 6.5, { clamp: 8 }),
      m('ParamBodyPosZ', 3.2, { clamp: 8 }),
      s('shakeX', -16),
      s('shakeY', 14),
    ],
    springs: 'user',
    stiffness: 1,
    damping: 1,
    intensity: 'none',
    tuning: 'hair',
    outputs: [{ param: 'ParamAhoge', node: 0 }],
  },
  {
    id: 'cat_ear',
    nodes: [node(0.6, 1.25, 5.4, 88, 1.0)],
    angle: [a('ParamBreath', 0.14), s('gravityY', 0.16)],
    move: [
      m('ParamAngleY', -0.036 * 20),
      m('ParamAngleZ', 0.014 * 20, { abs: true }),
      m('ParamBodyPosY', 7.5, { clamp: 8 }),
      m('ParamBodyPosZ', 3.8, { clamp: 8 }),
      s('shakeY', 14),
    ],
    springs: 'user',
    stiffness: 1,
    damping: 1,
    intensity: 'ear',
    outputs: [{ param: 'ParamCatEarBounce', node: 0 }],
  },
  {
    id: 'eye_jelly_x',
    nodes: [node(0.55, 1.35, 4.2, 95, 1.0)],
    angle: [],
    move: [
      m('ParamEyeBallX', -0.95 * 18),
      m('ParamAngleX', -0.016 * 18),
      m('ParamAngleZ', -0.018 * 18),
      m('ParamBodyPosX', -5.0, { clamp: 8 }),
      s('shakeX', -12),
    ],
    springs: 'fixed',
    stiffness: 1,
    damping: 0.85,
    intensity: 'jelly',
    outputs: [{ param: 'ParamEyeJellyX', node: 0 }],
  },
  {
    id: 'eye_jelly_y',
    nodes: [node(0.55, 1.45, 4.0, 98, 1.0)],
    angle: [],
    move: [
      m('ParamEyeBallY', -0.95 * 18),
      m('ParamAngleY', 0.018 * 18),
      m('ParamEyeLOpen', (0.55 * 18) / 2),
      m('ParamEyeROpen', (0.55 * 18) / 2),
      m('ParamBodyPosY', 4.5, { clamp: 8 }),
      m('ParamBodyPosZ', 2.2, { clamp: 8 }),
      s('shakeY', 12),
    ],
    springs: 'fixed',
    stiffness: 1,
    damping: 0.85,
    intensity: 'jelly',
    outputs: [{ param: 'ParamEyeJellyY', node: 0 }],
  },
  {
    id: 'lash_wiggle',
    nodes: [node(0.45, 1.5, 5.8, 120, 1.0)],
    angle: [],
    move: [
      m('ParamEyeLOpen', (0.72 * 16) / 2),
      m('ParamEyeROpen', (0.72 * 16) / 2),
      m('ParamAngleZ', -0.018 * 16),
    ],
    springs: 'fixed',
    stiffness: 1,
    damping: 1,
    intensity: 'jelly',
    outputs: [{ param: 'ParamLashWiggle', node: 0 }],
  },
  {
    id: 'skirt',
    nodes: [node(1.45, 0.95, 4.3, 32, 1.05), node(1.85, 1.15, 3.4, 24, 1.2)],
    angle: [...bodyTilt(1), s('breeze2', 0.65)],
    move: clothMove(1),
    springs: 'user',
    stiffness: 0.9,
    damping: 1,
    intensity: 'cloth',
    outputs: [
      { param: 'ParamSkirtSway', node: 0 },
      { param: 'ParamSkirtSway2', node: 1 },
    ],
  },
  {
    id: 'ribbon',
    nodes: [node(1.1, 1.15, 3.8, 34, 0.85), node(1.4, 1.35, 3.1, 26, 1.2)],
    angle: [...bodyTilt(1.15), s('breeze1', 1.25)],
    move: clothMove(1.32),
    springs: 'user',
    stiffness: 0.85,
    damping: 0.92,
    intensity: 'cloth',
    outputs: [{ param: 'ParamRibbonSway', node: 1 }],
  },
  {
    id: 'tail',
    nodes: [
      node(1.05, 0.9, 3.4, 28, 0.85),
      node(1.35, 1.15, 2.8, 22, 1.05),
      node(1.65, 1.35, 2.3, 17, 1.2),
    ],
    angle: [
      a('ParamBodyAngleZ', 0.48 / 12),
      a('ParamBodyAngleX', -0.25 / 15),
      s('gravityX', 0.65),
      s('aquatic', 1),
    ],
    move: [
      m('ParamBodyAngleX', -0.048 * 16),
      m('ParamBodyAngleZ', -0.052 * 16),
      m('ParamBodyPosX', -8.5, { clamp: 8 }),
      s('shakeX', -14),
    ],
    springs: 'user',
    stiffness: 0.78,
    damping: 0.82,
    intensity: 'cloth',
    outputs: [{ param: 'ParamTailSway', node: 2, clamp: 1.2 }],
  },
  {
    id: 'head_pendant',
    nodes: [node(0.85, 1.0, 4.6, 52, 0.9)],
    angle: [s('gravityX', 0.72)],
    move: hairMove(1.15),
    springs: 'user',
    stiffness: 1,
    damping: 1,
    intensity: 'none',
    tuning: 'hair',
    outputs: [{ param: 'ParamHeadPendant', node: 0 }],
  },
];
