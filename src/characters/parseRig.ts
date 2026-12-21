import { meshHash, type PartMesh } from '../engine/partMesh.ts';
import type { GlueStrength, RigGlue } from '../engine/glue.ts';
import { DEFAULT_ARM_SWING, type ArmSwingConfig } from '../engine/armFrame.ts';
import type {
  ExpressionPreset,
  Live2DPartMeta,
  PartGrip,
  PartGripMode,
  PartZAnchor,
  VowelPreset,
} from '../types/live2d.ts';
import { resolveEffectiveGripMode, resolveGripOrder } from '../engine/gripBinding.ts';
import { resolvePartZAnchors } from '../engine/zAnchor.ts';
import type {
  CharacterId,
  FaceTurnHairModel,
  FaceTurnShape,
  FaceTurnPlace,
  FeaturePlace,
  JawPlace,
  ParsedRigManifest,
  RigBustConfig,
  RigCapabilities,
  RigFaceTurnConfig,
  RigHeadRangeConfig,
  RigJawMeshConfig,
  RigMouthProfile,
} from './types.ts';
import { MOUTH_PROFILE_RANGES } from '../engine/mouthProfile.ts';
import {
  ROLE_NAMES,
  Role,
  authoredOpacity,
  headDeformerMayCarry,
  normalizeDeclaredRole,
  resolveRole,
  type RigRole,
} from '../engine/rigRoles.ts';
import { readAngleFade } from '../engine/angleFade.ts';
import { buildStrands } from '../engine/strandBend.ts';
import { HEAD_9_AXIS_POSE_KEYS as POSE_NAMES } from '../engine/head9Axis.ts';
import type { Head9AxisDeformer, Head9AxisRect, HeadTurnConfig } from '../engine/head9Axis.ts';
import type {
  Head9AxisGridPose as Pose,
  Head9AxisGridSet as OldPoses,
  Head9AxisPoseKey as PoseName,
} from '../engine/head9Axis.ts';
import {
  compileKeyforms,
  keyformCount,
  legacyPosesToKeyforms,
  KEYFORM_MAX_AXES,
  type KeyformPose,
  type RigKeyforms,
} from '../engine/keyforms.ts';
import { PARAM_DEFINITIONS, PART_GROUPS } from '../types/live2d.ts';
import { fillSelfMirror, mirrorKeyforms } from '../engine/keyformMirror.ts';
import { CONTROL_MAX_DEGREE, expandKeyforms } from '../engine/controlGrid.ts';
import {
  mirrorBrushes,
  type RigBlend,
  type RigBlendDeformerTarget,
  type RigBlendPartTarget,
  type VertexBrush,
  type VertexShape,
} from '../engine/blends.ts';
import { MIRROR_NEGATE, mirrorParam, mirrorPose } from '../engine/keyformMirror.ts';
import {
  PHYSICS_SIGNALS,
  type PhysicsChainSpec,
  type PhysicsNode,
  type PhysicsOutput,
  type PhysicsTerm,
} from '../engine/physicsChains.ts';

/** One problem found while reading a rig: where it is and what is wrong. */
interface RigIssue {
  readonly path: string;
  readonly message: string;
}

/**
 * Thrown when a rig section has problems. Lists every problem found in that section at once
 * (each with its field path), so an author can fix them all in one pass.
 */
class RigValidationError extends Error {
  readonly issues: readonly RigIssue[];
  constructor(issues: readonly RigIssue[]) {
    super(
      `rig.json has ${issues.length} problem${issues.length === 1 ? '' : 's'}:\n` +
        issues.map((i) => `- ${i.path}: ${i.message}`).join('\n')
    );
    this.name = 'RigValidationError';
    this.issues = issues;
  }
}

/** Runs fn; on failure records its issue(s) under path instead of stopping. */
function collect(issues: RigIssue[], path: string, fn: () => void): boolean {
  try {
    fn();
    return true;
  } catch (e) {
    if (e instanceof RigValidationError) issues.push(...e.issues);
    else issues.push({ path, message: (e as Error).message });
    return false;
  }
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function asNumber(v: unknown, field: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new Error(`Invalid numeric field "${field}" in rig.json`);
  }
  return v;
}

function asString(v: unknown, field: string): string {
  if (typeof v !== 'string' || v.length === 0) {
    throw new Error(`Invalid string field "${field}" in rig.json`);
  }
  return v;
}

function asPair(v: unknown, field: string): [number, number] {
  if (!Array.isArray(v) || v.length < 2) {
    throw new Error(`Invalid coordinate pair "${field}" in rig.json`);
  }
  return [asNumber(v[0], `${field}[0]`), asNumber(v[1], `${field}[1]`)];
}

function toCanvasPixels(pair: [number, number], width: number, height: number): [number, number] {
  if (pair[0] <= 1.5 && pair[1] <= 1.5) {
    return [pair[0] * width, pair[1] * height];
  }
  return [pair[0], pair[1]];
}

/** parts[].mesh: { vertices: [x, y, ...] canvas px inside the part box, triangles, hash }. */
function parsePartMesh(
  raw: unknown,
  label: string,
  bounds: { x: number; y: number; w: number; h: number }
): PartMesh {
  if (!isRecord(raw)) throw new Error(`Invalid "${label}": expected { vertices, triangles, hash }`);
  const { vertices, triangles, hash } = raw;
  if (
    !Array.isArray(vertices) ||
    vertices.length < 6 ||
    vertices.length % 2 ||
    !vertices.every((v) => typeof v === 'number' && Number.isFinite(v))
  ) {
    throw new Error(
      `Invalid "${label}.vertices": expected x, y pairs of numbers (at least 3 points)`
    );
  }
  const n = vertices.length / 2;
  if (n > 65535) throw new Error(`Invalid "${label}.vertices": ${n} points, at most 65535`);
  for (let i = 0; i < n; i++) {
    const x = vertices[2 * i] as number,
      y = vertices[2 * i + 1] as number;
    if (
      x < bounds.x - 0.5 ||
      x > bounds.x + bounds.w + 0.5 ||
      y < bounds.y - 0.5 ||
      y > bounds.y + bounds.h + 0.5
    ) {
      throw new Error(
        `Invalid "${label}.vertices": point ${i} (${x}, ${y}) is outside the part box ${bounds.x},${bounds.y} ${bounds.w}x${bounds.h}`
      );
    }
  }
  if (
    !Array.isArray(triangles) ||
    !triangles.length ||
    triangles.length % 3 ||
    !triangles.every((t) => Number.isInteger(t) && (t as number) >= 0 && (t as number) < n)
  ) {
    throw new Error(`Invalid "${label}.triangles": expected index triples, each below ${n}`);
  }
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i] as number;
    const b = triangles[i + 1] as number;
    const c = triangles[i + 2] as number;
    if (a === b || b === c || a === c) {
      throw new Error(
        `Invalid "${label}.triangles": degenerate triangle [${a}, ${b}, ${c}] at index ${i}`
      );
    }
  }
  const want = meshHash(vertices as number[], triangles as number[]);
  if (hash !== want) {
    throw new Error(
      `"${label}.hash" is ${JSON.stringify(hash)} but the vertices and triangles hash to "${want}": regenerate the mesh in the tool that made the rig (data written against the old mesh no longer fits)`
    );
  }
  return { vertices: vertices as number[], triangles: triangles as number[], hash: want };
}

const VALID_GROUPS = new Set<Live2DPartMeta['group']>(PART_GROUPS);

function fnv1aHash(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

/** Torso layers that can host a chest region (the parts the bust field deforms). */

const FACE_TURN_SHAPE_LIMITS: Readonly<Record<keyof FaceTurnShape, readonly [number, number]>> = {
  farEye: [0, 0.6],
  tiltLevel: [-0.3, 0.3],
  tiltUp: [0, 2],
  tiltDown: [0, 2],
  foreheadUp: [0, 0.6],
  lowerDown: [0, 0.6],
  bow: [0, 3],
  mouthBow: [0, 0.15],
  neckUp: [0, 0.5],
  jawShadowUp: [0, 2],
  sideHairNear: [0, 0.5],
  pitchExtra: [0, 0.6],
  pitchExtraDown: [0, 0.6],
  mouthDown: [0, 0.3],
  neckFlareUp: [0, 2],
  neckHang: [0, 1],
  eyeInside: [0, 1],
  eyeArch: [0, 0.2],
  eyeLidDown: [0, 0.4],
};

/** Reads rig.json `mouth` profile gains and validates every field's range. */
function parseMouthProfile(raw: unknown): RigMouthProfile {
  if (!isRecord(raw)) throw new Error('Invalid "mouth" in rig.json: expected an object');
  const out: Record<string, number> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (!Object.hasOwn(MOUTH_PROFILE_RANGES, key)) {
      throw new Error(`Unknown key "${key}" in "mouth"`);
    }
    const r = MOUTH_PROFILE_RANGES[key as keyof typeof MOUTH_PROFILE_RANGES];
    const v = asNumber(value, `mouth.${key}`);
    if ((r.minExclusive ? v <= r.min : v < r.min) || (r.maxExclusive ? v >= r.max : v > r.max)) {
      throw new Error(
        `Invalid "mouth.${key}" in rig.json: expected a number in ${r.minExclusive ? '(' : '['}${r.min}, ${r.max}${r.maxExclusive ? ')' : ']'}`
      );
    }
    out[key] = v;
  }
  return out;
}

function fingerprintMouthProfile(mouth: RigMouthProfile): string {
  return (Object.keys(MOUTH_PROFILE_RANGES) as (keyof RigMouthProfile)[])
    .map((k) => mouth[k] ?? '')
    .join(',');
}

/** Reads faceTurn.shape, keeping only known numeric fields inside their limits. */
function parseFaceTurnShape(raw: unknown): FaceTurnShape | undefined {
  if (!isRecord(raw)) return undefined;
  const out: Record<string, number> = {};
  for (const [key, [lo, hi]] of Object.entries(FACE_TURN_SHAPE_LIMITS)) {
    const v = raw[key];
    if (typeof v === 'number' && Number.isFinite(v)) out[key] = Math.max(lo, Math.min(hi, v));
  }
  return Object.keys(out).length ? (out as FaceTurnShape) : undefined;
}

/** Reads faceTurn.place: known features only, each list complete and within 40 px. */
function parseFaceTurnPlace(raw: unknown): FaceTurnPlace | undefined {
  if (!isRecord(raw)) return undefined;
  const list = (v: unknown, n: number): number[] | undefined =>
    Array.isArray(v) && v.length === n && v.every((k) => Number.isFinite(k))
      ? v.map((k: number) => Math.max(-40, Math.min(40, k)))
      : undefined;
  const out: Record<string, FeaturePlace | JawPlace> = {};
  for (const key of ['eyes', 'nose', 'mouth']) {
    const f = raw[key];
    if (!isRecord(f)) continue;
    const turn = list(f.turn, 3),
      drop = list(f.drop, 2),
      far = key === 'eyes' ? list(f.far, 3) : undefined;
    const at = key === 'nose' && Array.isArray(f.skin) ? f.skin : [];
    const skin =
      at.length === 3 && at.every((k) => Number.isFinite(k)) && at[2] > 0 ? at : undefined;
    const lineAbove =
      key === 'nose' && typeof f.lineAbove === 'number' && Number.isFinite(f.lineAbove)
        ? f.lineAbove
        : undefined;
    const turnEnd =
      typeof f.turnEnd === 'number' && Number.isFinite(f.turnEnd)
        ? Math.max(0, Math.min(1.5, f.turnEnd))
        : undefined;
    if (turn || drop || far)
      out[key] = {
        ...(turn && { turn }),
        ...(turnEnd !== undefined && { turnEnd }),
        ...(drop && { drop }),
        ...(far && { far }),
        ...(skin && { skin }),
        ...(lineAbove !== undefined && { lineAbove }),
      } as FeaturePlace;
  }
  const positiveCurve = (k: number[] | undefined): k is number[] => {
    if (!k || !k.every((x) => x > 0)) return false;
    const a = (k[2] + k[0]) / 2 - k[1];
    const b = (k[2] - k[0]) / 2;
    return !(a > 0 && Math.abs(b) < 2 * a && 4 * a * k[1] <= b * b);
  };
  const j = raw.jaw;
  if (isRecord(j)) {
    const turn = list(j.turn, 3),
      above = list(j.above, 3);
    const { corner, below, across, lift } = j;
    if (
      turn &&
      positiveCurve(above) &&
      typeof corner === 'number' &&
      typeof below === 'number' &&
      typeof across === 'number' &&
      typeof lift === 'number' &&
      [corner, below, across, lift].every(Number.isFinite) &&
      below > 0 &&
      across > 0
    ) {
      const reach = isRecord(j.hair) ? list(j.hair.out, 3) : undefined;
      const low = isRecord(j.hair) ? j.hair.below : undefined;
      const hair =
        positiveCurve(reach) && typeof low === 'number' && Number.isFinite(low) && low > 0
          ? { out: reach, below: low }
          : undefined;
      out.jaw = {
        turn,
        above,
        corner,
        below,
        across,
        lift,
        ...(hair && { hair }),
      } as unknown as JawPlace;
    }
  }
  return Object.keys(out).length ? out : undefined;
}

function isBustTorsoPartId(id: string): boolean {
  return (
    id === 'body_inner' ||
    id.startsWith('body_') ||
    id.startsWith('jacket_torso') ||
    id.startsWith('bodice_')
  );
}

/**
 * Resolves the chest region for the local bust mesh-deformation field.
 *
 * Explicit `bust` blocks in rig.json win. They follow the same unit convention as the pivots:
 * schema 2 = canvas pixels; schema 1 = normalized (points by W/H, radius by W/H).
 * Without one, the region is estimated from the face landmarks (one "eye-to-neck" unit below
 * the neck, slightly wider than the eyes) at a conservative amount, so community rigs still
 * work. Rigs without any torso layer get null and the feature stays off.
 * `"bust": false` or `null` turns it off explicitly; any other non-object value throws.
 */
function resolveRigBust(
  raw: unknown,
  schema: 1 | 2,
  canvasWidth: number,
  canvasHeight: number,
  neckPivot: readonly [number, number],
  eyeLCenter: readonly [number, number],
  eyeRCenter: readonly [number, number],
  parts: readonly Live2DPartMeta[]
): RigBustConfig | null {
  // Explicit opt-out; anything else that isn't an object is an authoring error, not "estimate".
  if (raw === false || raw === null) return null;
  if (raw !== undefined && !isRecord(raw)) {
    throw new Error('Invalid "bust" in rig.json: expected an object, false, or null');
  }
  if (!parts.some((p) => isBustTorsoPartId(p.id))) return null;

  if (isRecord(raw)) {
    const left = asPair(raw.left, 'bust.left');
    const right = asPair(raw.right, 'bust.right');
    const radius = asPair(raw.radius, 'bust.radius');
    const normalized =
      schema === 1 && left[0] <= 1.5 && left[1] <= 1.5 && right[0] <= 1.5 && right[1] <= 1.5;
    const sx = normalized ? canvasWidth : 1;
    const sy = normalized ? canvasHeight : 1;
    const rNorm = normalized && radius[0] <= 1.5 && radius[1] <= 1.5;
    const amountRaw = raw.amount === undefined ? 1 : asNumber(raw.amount, 'bust.amount');
    return {
      left: [left[0] * sx, left[1] * sy],
      right: [right[0] * sx, right[1] * sy],
      radius: [
        Math.max(4, radius[0] * (rNorm ? canvasWidth : 1)),
        Math.max(4, radius[1] * (rNorm ? canvasHeight : 1)),
      ],
      amount: Math.max(0, Math.min(2, amountRaw)),
      explicit: true,
    };
  }

  const eyeY = (eyeLCenter[1] + eyeRCenter[1]) * 0.5;
  const headUnit = Math.max(24, neckPivot[1] - eyeY);
  const eyeHalf = Math.max(12, Math.abs(eyeLCenter[0] - eyeRCenter[0]) * 0.5);
  const leftSign = eyeLCenter[0] >= eyeRCenter[0] ? 1 : -1;
  const halfSep = eyeHalf * 1.2;
  const cy = neckPivot[1] + headUnit * 1.05;
  const rx = halfSep * 0.95;
  return {
    left: [neckPivot[0] + leftSign * halfSep, cy],
    right: [neckPivot[0] - leftSign * halfSep, cy],
    radius: [rx, rx * 0.92],
    amount: 0.6,
    explicit: false,
  };
}

const isPoseKey = (key: string): key is PoseName => (POSE_NAMES as readonly string[]).includes(key);

/** A list of exactly `len` offsets in canvas pixels, none of them further than `maxAbsDelta` either way. */
function parseGrid16(raw: unknown, field: string, maxAbsDelta: number, len = 16): number[] {
  if (!Array.isArray(raw) || raw.length !== len) {
    throw new Error(
      `Invalid "${field}" in rig.json: expected a ${len}-number grid, got ${
        Array.isArray(raw) ? `${raw.length} numbers` : JSON.stringify(raw)?.slice(0, 40)
      }`
    );
  }
  return raw.map((entry, i) => {
    const offset = asNumber(entry, `${field}[${i}]`);
    if (offset > maxAbsDelta || offset < -maxAbsDelta) {
      throw new Error(
        `"${field}[${i}]": delta ${offset}px exceeds the ${maxAbsDelta}px a point may move`
      );
    }
    return offset;
  });
}

/**
 * One pose (keyform) of a deformer: `dx` and `dy` with one offset per point. A rotation deformer
 * may add `angle` and `scale`; a control-net form may add `detail`, extra offsets for some of the
 * `detailPoints` points of the lattice it is evaluated on.
 */
function readPose(
  raw: unknown,
  field: string,
  maxAbsDelta: number,
  len = 16,
  rotation = false,
  detailPoints = 0
): Pose {
  if (!isRecord(raw)) throw new Error(`"${field}" in rig.json must be an object holding dx and dy`);
  const known = [
    'dx',
    'dy',
    ...(rotation ? ['angle', 'scale'] : []),
    ...(detailPoints > 0 ? ['detail'] : []),
  ];
  const stray = Object.keys(raw).find((key) => !known.includes(key));
  if (stray !== undefined) throw new Error(`Unknown key "${stray}" in "${field}"`);
  let angle: number | undefined;
  let scale: number | undefined;
  if (rotation && raw.angle !== undefined) {
    angle = asNumber(raw.angle, `${field}.angle`);
    if (Math.abs(angle) > 180)
      throw new Error(`Invalid "${field}.angle": expected -180..180 degrees`);
  }
  if (rotation && raw.scale !== undefined) {
    scale = asNumber(raw.scale, `${field}.scale`);
    if (scale < 0.1 || scale > 10) throw new Error(`Invalid "${field}.scale": expected 0.1..10`);
  }
  let detail: { idx: number[]; dx: number[]; dy: number[] } | undefined;
  if (raw.detail !== undefined) {
    const d = raw.detail;
    const f = `${field}.detail`;
    if (!isRecord(d) || !Array.isArray(d.idx) || !Array.isArray(d.dx) || !Array.isArray(d.dy)) {
      throw new Error(`Invalid "${f}": expected { idx, dx, dy } arrays`);
    }
    if (d.dx.length !== d.idx.length || d.dy.length !== d.idx.length) {
      throw new Error(
        `Invalid "${f}": idx, dx and dy must have the same length (${d.idx.length}, ${d.dx.length}, ${d.dy.length})`
      );
    }
    const seen = new Set<number>();
    const idx = d.idx.map((v: unknown, i: number) => {
      if (!Number.isInteger(v) || (v as number) < 0 || (v as number) >= detailPoints) {
        throw new Error(
          `Invalid "${f}.idx[${i}]": expected a lattice point index 0..${detailPoints - 1}, got ${JSON.stringify(v)}`
        );
      }
      if (seen.has(v as number))
        throw new Error(`Invalid "${f}.idx[${i}]": point ${v} is listed twice`);
      seen.add(v as number);
      return v as number;
    });
    detail = {
      idx,
      dx: parseGrid16(d.dx, `${f}.dx`, maxAbsDelta, idx.length),
      dy: parseGrid16(d.dy, `${f}.dy`, maxAbsDelta, idx.length),
    };
  }
  const dx = parseGrid16(raw.dx, `${field}.dx`, maxAbsDelta, len);
  const dy = parseGrid16(raw.dy, `${field}.dy`, maxAbsDelta, len);
  return Object.assign(
    { dx, dy },
    angle === undefined ? null : { angle },
    scale === undefined ? null : { scale },
    detail ? { detail } : null
  );
}

/**
 * The poses an old rig writes straight into a deformer, under the nine head-pose names. Every key
 * of `raw` that is not in `skip` has to be one of those names.
 */
function readOldPoses(
  raw: Record<string, unknown>,
  field: string,
  maxAbsDelta: number,
  skip: ReadonlySet<string>,
  len: number,
  rotation: boolean
): OldPoses {
  const poses: { [K in PoseName]?: Pose } = {};
  for (const key of Object.keys(raw)) {
    if (skip.has(key) || raw[key] === undefined) continue;
    if (!isPoseKey(key)) {
      throw new Error(
        `"${field}" has "${key}", which is not a head pose (${POSE_NAMES.join(', ')})`
      );
    }
    poses[key] = readPose(raw[key], `${field}.${key}`, maxAbsDelta, len, rotation);
  }
  return poses;
}

const PARAM_DEFINITION_BY_ID = new Map<string, (typeof PARAM_DEFINITIONS)[number]>(
  PARAM_DEFINITIONS.map((d) => [d.id, d])
);
const KEYFORMS_KEYS = new Set(['axes', 'keys', 'forms', 'mirror', 'interpolation']);
const MIRROR_DEFORMER_KEYS = new Set([
  'id',
  'name',
  'parent',
  'parts',
  'mirrorOf',
  'bounds',
  'origin',
  'overrides',
]);

/**
 * Parses a deformer's parameter-driven keyform grid. Axes must be registered parameters; keys
 * ascend; forms hold one entry per key combination (first axis fastest), null = omitted.
 */
function parseKeyforms(
  raw: unknown,
  field: string,
  pointCount: number,
  rotation: boolean,
  maxAbsDelta: number,
  cols: number,
  rows: number,
  /** Control-net keyforms: the evaluation lattice that form "detail" addresses. */
  detailLattice?: readonly [number, number]
): RigKeyforms {
  if (!isRecord(raw)) {
    throw new Error(`Invalid "${field}": expected an object with axes, keys and forms`);
  }
  for (const key of Object.keys(raw)) {
    if (!KEYFORMS_KEYS.has(key)) throw new Error(`Unknown key "${key}" in "${field}"`);
  }
  const rawAxes = raw.axes;
  if (!Array.isArray(rawAxes) || rawAxes.length < 1 || rawAxes.length > KEYFORM_MAX_AXES) {
    throw new Error(`Invalid "${field}.axes": expected 1..${KEYFORM_MAX_AXES} parameter ids`);
  }
  const axes: string[] = [];
  const defaults: number[] = [];
  rawAxes.forEach((id: unknown, i: number) => {
    const def = typeof id === 'string' ? PARAM_DEFINITION_BY_ID.get(id) : undefined;
    if (!def) {
      throw new Error(`Unknown parameter ${JSON.stringify(id)} in "${field}.axes[${i}]"`);
    }
    if (axes.includes(def.id))
      throw new Error(`Duplicate parameter "${def.id}" in "${field}.axes"`);
    axes.push(def.id);
    defaults.push(def.defaultValue);
  });
  const rawKeys = raw.keys;
  if (!Array.isArray(rawKeys) || rawKeys.length !== axes.length) {
    throw new Error(`Invalid "${field}.keys": expected one key list per axis (${axes.length})`);
  }
  const keys = rawKeys.map((list: unknown, a: number) => {
    const f = `${field}.keys[${a}]`;
    if (!Array.isArray(list) || list.length < 1)
      throw new Error(`Invalid "${f}": expected a non-empty array`);
    const out = list.map((v: unknown, i: number) => asNumber(v, `${f}[${i}]`));
    for (let i = 1; i < out.length; i++) {
      if (!(out[i] > out[i - 1]))
        throw new Error(`Invalid "${f}": keys must ascend (${out[i - 1]} then ${out[i]})`);
    }
    return out;
  });
  const total = keyformCount(keys);
  const rawForms = raw.forms;
  if (!Array.isArray(rawForms) || rawForms.length !== total) {
    throw new Error(
      `Invalid "${field}.forms": expected ${total} entries (${keys.map((k) => k.length).join(' x ')} keys), got ${
        Array.isArray(rawForms) ? rawForms.length : typeof rawForms
      }`
    );
  }
  const formIssues: RigIssue[] = [];
  const forms: (KeyformPose | null)[] = rawForms.map((form: unknown, i: number) => {
    if (form === null) return null;
    let pose: KeyformPose | null = null;
    collect(formIssues, `${field}.forms[${i}]`, () => {
      pose = readPose(
        form,
        `${field}.forms[${i}]`,
        maxAbsDelta,
        pointCount,
        rotation,
        detailLattice ? (detailLattice[0] + 1) * (detailLattice[1] + 1) : 0
      );
    });
    return pose;
  });
  if (formIssues.length > 0) throw new RigValidationError(formIssues);
  if (
    raw.interpolation !== undefined &&
    raw.interpolation !== 'linear' &&
    raw.interpolation !== 'extended'
  ) {
    throw new Error(`Invalid "${field}.interpolation": expected "linear" or "extended"`);
  }
  let kf: RigKeyforms = {
    axes,
    keys,
    defaults,
    forms,
    ...(raw.interpolation === 'extended' ? { interpolation: 'extended' as const } : {}),
  };
  if (raw.mirror !== undefined) {
    if (typeof raw.mirror !== 'boolean')
      throw new Error(`Invalid "${field}.mirror": expected true or false`);
    if (raw.mirror) {
      // Symmetric deformer: forms left out on one side come from their mirror counterparts.
      const res = fillSelfMirror(kf, cols, rows, rotation, detailLattice);
      if ('error' in res) throw new Error(`Invalid "${field}.mirror": ${res.error}`);
      kf = res.keyforms;
    }
  }
  try {
    compileKeyforms(kf, pointCount);
  } catch (e) {
    throw new Error(`Invalid "${field}": ${(e as Error).message}`);
  }
  return kf;
}

/**
 * Parses a deformer list. 'legacy': head9Axis.deformers with 3x3 pose keys (converted to a
 * keyform grid). 'keyforms': top-level deformers, each with a `keyforms` grid.
 */
function parseDeformerList(
  list: unknown,
  listField: string,
  partById: ReadonlyMap<string, Live2DPartMeta>,
  maxAbsDelta: number,
  mode: 'legacy' | 'keyforms',
  mirrorAxisX = 0,
  /** Legacy mode: head9Axis.interpolation, applied to every converted deformer. */
  legacyInterpolation?: 'extended'
): Head9AxisDeformer[] {
  if (!Array.isArray(list)) {
    throw new Error(`Invalid "${listField}" in rig.json: expected an array`);
  }
  const deformers: Head9AxisDeformer[] = [];
  const seenIds = new Set<string>();
  const boundPartIds = new Set<string>();
  const issues: RigIssue[] = [];
  list.forEach((rawDef: unknown, index: number) => {
    const rawId = isRecord(rawDef) && typeof rawDef.id === 'string' ? rawDef.id : '';
    const at = `${listField}[${index}]`;
    const label = rawId ? `${at} (${rawId})` : at;
    const before = issues.length;
    collect(issues, label, () => parseOneDeformer(rawDef, index));
    // Nested issues (e.g. per keyform) carry the bare index path: name the deformer there too.
    for (let i = before; i < issues.length; i++) {
      const issue = issues[i];
      if (rawId && issue.path.startsWith(at) && !issue.path.startsWith(label)) {
        issues[i] = { path: label + issue.path.slice(at.length), message: issue.message };
      }
    }
  });
  if (issues.length > 0) throw new RigValidationError(issues);
  return deformers;

  function parseOneDeformer(rawDef: unknown, index: number): void {
    const field = `${listField}[${index}]`;
    if (!isRecord(rawDef)) throw new Error(`Invalid "${field}": expected an object`);
    const id = rawDef.id;
    if (typeof id !== 'string' || id.length === 0) throw new Error(`Invalid "${field}.id"`);
    if (seenIds.has(id)) throw new Error(`Duplicate deformer id "${id}" in "${listField}"`);
    seenIds.add(id);
    const parent = rawDef.parent;
    if (
      parent !== undefined &&
      (typeof parent !== 'string' || !seenIds.has(parent) || parent === id)
    ) {
      throw new Error(`Invalid "${field}.parent": must name a deformer listed before it`);
    }
    const name = rawDef.name;
    if (name !== undefined && typeof name !== 'string') throw new Error(`Invalid "${field}.name"`);
    if (!Array.isArray(rawDef.parts) || rawDef.parts.some((p) => typeof p !== 'string')) {
      throw new Error(`Invalid "${field}.parts": expected an array of part IDs`);
    }
    for (const partId of rawDef.parts as string[]) {
      const part = partById.get(partId);
      if (!part) throw new Error(`Unknown part "${partId}" in "${field}.parts"`);
      const { role } = resolveRole(part);
      if (!headDeformerMayCarry(role) && !part.rideHead) {
        throw new Error(
          `Part "${partId}" has role "${role}", which follows the body; ` +
            `deformer "${id}" moves with the head and cannot carry it (a neck that should stretch with the head: set "rideHead": true on the part)`
        );
      }
      if (boundPartIds.has(partId)) {
        throw new Error(`Part "${partId}" is bound to more than one deformer`);
      }
      boundPartIds.add(partId);
    }
    if (mode === 'keyforms' && rawDef.mirrorOf !== undefined) {
      parseMirroredDeformer(
        rawDef,
        field,
        id,
        name as string | undefined,
        parent as string | undefined
      );
      return;
    }
    if (!isRecord(rawDef.bounds)) throw new Error(`Invalid "${field}.bounds": expected an object`);
    const b = rawDef.bounds;
    const bounds = {
      x: asNumber(b.x, `${field}.bounds.x`),
      y: asNumber(b.y, `${field}.bounds.y`),
      w: asNumber(b.w, `${field}.bounds.w`),
      h: asNumber(b.h, `${field}.bounds.h`),
    };
    if (bounds.w <= 0 || bounds.h <= 0)
      throw new Error(`Invalid "${field}.bounds": w and h must be positive`);
    let lattice: [number, number] | undefined;
    if (rawDef.lattice !== undefined) {
      const l = rawDef.lattice;
      if (
        !Array.isArray(l) ||
        l.length !== 2 ||
        l.some((n) => !Number.isInteger(n) || (n as number) < 1 || (n as number) > 16)
      ) {
        throw new Error(`Invalid "${field}.lattice": expected [columns, rows] integers in 1..16`);
      }
      lattice = [l[0] as number, l[1] as number];
    }
    const type = rawDef.type;
    if (type !== undefined && type !== 'warp' && type !== 'rotation') {
      throw new Error(`Invalid "${field}.type": expected "warp" or "rotation"`);
    }
    const rotation = type === 'rotation';
    let origin: [number, number] | undefined;
    if (rotation) {
      if (lattice) throw new Error(`Invalid "${field}": a rotation deformer has no lattice`);
      const o = rawDef.origin;
      if (!Array.isArray(o) || o.length !== 2) {
        throw new Error(`Invalid "${field}.origin": expected [x, y]`);
      }
      origin = [asNumber(o[0], `${field}.origin[0]`), asNumber(o[1], `${field}.origin[1]`)];
    } else if (rawDef.origin !== undefined) {
      throw new Error(`Invalid "${field}.origin": only rotation deformers have an origin`);
    }
    const len = rotation ? 1 : lattice ? (lattice[0] + 1) * (lattice[1] + 1) : 16;
    let gridSet: OldPoses = {};
    let keyforms: RigKeyforms;
    let control: [number, number] | undefined;
    let controlKeyforms: RigKeyforms | undefined;
    if (mode === 'legacy') {
      gridSet = readOldPoses(rawDef, field, maxAbsDelta, DEFORMER_META_KEYS, len, rotation);
      keyforms = legacyPosesToKeyforms(gridSet);
      if (legacyInterpolation) keyforms = { ...keyforms, interpolation: legacyInterpolation };
    } else {
      for (const key of Object.keys(rawDef)) {
        if (!DEFORMER_META_KEYS.has(key) && key !== 'keyforms' && key !== 'control') {
          throw new Error(`Unknown key "${key}" in "${field}"`);
        }
      }
      if (rawDef.control !== undefined) {
        // Keyforms are Bezier control points; sample them onto the evaluation lattice.
        const c = rawDef.control;
        if (rotation)
          throw new Error(`Invalid "${field}.control": a rotation deformer has no control grid`);
        if (!lattice)
          throw new Error(
            `Invalid "${field}.control": needs a "lattice" (the evaluation grid it is sampled onto)`
          );
        if (
          !Array.isArray(c) ||
          c.length !== 2 ||
          c.some(
            (n) => !Number.isInteger(n) || (n as number) < 1 || (n as number) > CONTROL_MAX_DEGREE
          )
        ) {
          throw new Error(
            `Invalid "${field}.control": expected [u, v] degrees in 1..${CONTROL_MAX_DEGREE}, got ${JSON.stringify(c)}`
          );
        }
        if ((c[0] as number) > lattice[0] || (c[1] as number) > lattice[1]) {
          throw new Error(
            `Invalid "${field}.control": [${c.join(', ')}] is finer than the lattice [${lattice.join(', ')}]`
          );
        }
        control = [c[0] as number, c[1] as number];
        controlKeyforms = parseKeyforms(
          rawDef.keyforms,
          `${field}.keyforms`,
          (control[0] + 1) * (control[1] + 1),
          false,
          maxAbsDelta,
          control[0],
          control[1],
          lattice
        );
        keyforms = expandKeyforms(controlKeyforms, lattice[0], lattice[1], control[0], control[1]);
      } else {
        keyforms = parseKeyforms(
          rawDef.keyforms,
          `${field}.keyforms`,
          len,
          rotation,
          maxAbsDelta,
          rotation ? 1 : lattice ? lattice[0] : 3,
          rotation ? 1 : lattice ? lattice[1] : 3
        );
      }
    }
    deformers.push({
      ...gridSet,
      ...(lattice ? { lattice } : {}),
      ...(rotation ? { type: 'rotation' as const, origin } : {}),
      id,
      ...(name !== undefined ? { name } : {}),
      ...(parent !== undefined ? { parent } : {}),
      parts: [...(rawDef.parts as string[])],
      bounds,
      keyforms,
      ...(control ? { control, controlKeyforms } : {}),
    });
  }

  /**
   * A deformer that is the mirror image of an earlier one (eye_L from eye_R): same lattice and
   * type, keyforms mirrored (axes mapped, x deltas flipped), box and origin mirrored across the
   * rig's mirror line unless given. `overrides` replaces single forms of the mirrored grid.
   */
  function parseMirroredDeformer(
    rawDef: Record<string, unknown>,
    field: string,
    id: string,
    name: string | undefined,
    parent: string | undefined
  ): void {
    const extra = Object.keys(rawDef).filter((key) => !MIRROR_DEFORMER_KEYS.has(key));
    if (extra.length > 0) {
      throw new Error(
        `Unknown key${extra.length > 1 ? 's' : ''} ${extra.map((k) => `"${k}"`).join(', ')} in "${field}": a mirrored deformer takes ` +
          `${[...MIRROR_DEFORMER_KEYS].join(', ')}; its shape comes from mirrorOf, so change single forms with overrides`
      );
    }
    const srcId = rawDef.mirrorOf;
    const src = typeof srcId === 'string' ? deformers.find((d) => d.id === srcId) : undefined;
    if (!src || !src.keyforms) {
      throw new Error(
        `Invalid "${field}.mirrorOf": must name a deformer listed before it, got ${JSON.stringify(srcId)}`
      );
    }
    if (src.mirrorOf)
      throw new Error(
        `Invalid "${field}.mirrorOf": "${src.id}" is itself a mirror; mirror its source "${src.mirrorOf}"`
      );
    const rotation = src.type === 'rotation';
    const cols = rotation ? 1 : src.lattice ? src.lattice[0] : 3;
    const rows = rotation ? 1 : src.lattice ? src.lattice[1] : 3;
    const len = rotation ? 1 : (cols + 1) * (rows + 1);
    let bounds: Head9AxisRect;
    if (rawDef.bounds !== undefined) {
      if (!isRecord(rawDef.bounds))
        throw new Error(`Invalid "${field}.bounds": expected an object`);
      const b = rawDef.bounds;
      bounds = {
        x: asNumber(b.x, `${field}.bounds.x`),
        y: asNumber(b.y, `${field}.bounds.y`),
        w: asNumber(b.w, `${field}.bounds.w`),
        h: asNumber(b.h, `${field}.bounds.h`),
      };
      if (bounds.w <= 0 || bounds.h <= 0)
        throw new Error(`Invalid "${field}.bounds": w and h must be positive`);
    } else {
      bounds = {
        x: 2 * mirrorAxisX - src.bounds.x - src.bounds.w,
        y: src.bounds.y,
        w: src.bounds.w,
        h: src.bounds.h,
      };
    }
    let origin: [number, number] | undefined;
    if (rotation) {
      origin =
        rawDef.origin !== undefined
          ? asPair(rawDef.origin, `${field}.origin`)
          : [2 * mirrorAxisX - src.origin![0], src.origin![1]];
    } else if (rawDef.origin !== undefined) {
      throw new Error(`Invalid "${field}.origin": only rotation deformers have an origin`);
    }
    const ctrl = src.control;
    const authorLen = ctrl ? (ctrl[0] + 1) * (ctrl[1] + 1) : len;
    const mirrored = ctrl
      ? mirrorKeyforms(
          src.controlKeyforms!,
          ctrl[0],
          ctrl[1],
          false,
          (p) => PARAM_DEFINITION_BY_ID.get(p)?.defaultValue ?? 0,
          src.lattice
        )
      : mirrorKeyforms(
          src.keyforms,
          cols,
          rows,
          rotation,
          (p) => PARAM_DEFINITION_BY_ID.get(p)?.defaultValue ?? 0
        );
    const forms = [...mirrored.forms];
    if (rawDef.overrides !== undefined) {
      if (!isRecord(rawDef.overrides))
        throw new Error(`Invalid "${field}.overrides": expected { "<form index>": form }`);
      const issues: RigIssue[] = [];
      for (const [k, v] of Object.entries(rawDef.overrides)) {
        const i = Number(k);
        const at = `${field}.overrides.${k}`;
        if (!Number.isInteger(i) || i < 0 || i >= forms.length) {
          issues.push({
            path: at,
            message: `form index must be 0..${forms.length - 1} (${mirrored.keys.map((x) => x.length).join(' x ')} keys)`,
          });
          continue;
        }
        collect(issues, at, () => {
          forms[i] =
            v === null ? null : readPose(v, at, maxAbsDelta, authorLen, rotation, ctrl ? len : 0);
        });
      }
      if (issues.length > 0) throw new RigValidationError(issues);
    }
    const authored: RigKeyforms = { ...mirrored, forms };
    const keyforms = ctrl ? expandKeyforms(authored, cols, rows, ctrl[0], ctrl[1]) : authored;
    try {
      compileKeyforms(authored, authorLen);
    } catch (e) {
      throw new Error(`Invalid "${field}": ${(e as Error).message}`);
    }
    deformers.push({
      ...(src.lattice ? { lattice: src.lattice } : {}),
      ...(rotation ? { type: 'rotation' as const, origin } : {}),
      id,
      ...(name !== undefined ? { name } : {}),
      ...(parent !== undefined ? { parent } : {}),
      parts: [...(rawDef.parts as string[])],
      bounds,
      keyforms,
      ...(ctrl ? { control: ctrl, controlKeyforms: authored } : {}),
      mirrorOf: src.id,
    });
  }
}

const PHYSICS_ROOT_KEYS = new Set(['chains', 'fps']);
const PHYSICS_CHAIN_KEYS = new Set([
  'id',
  'nodes',
  'angle',
  'move',
  'springs',
  'stiffness',
  'damping',
  'intensity',
  'tuning',
  'outputs',
  'limit',
  'mix',
]);
const PHYSICS_NODE_KEYS = ['length', 'reaction', 'damping', 'stiffness', 'scale'] as const;
const PHYSICS_SIGNAL_SET = new Set<string>(PHYSICS_SIGNALS);
const PHYSICS_INTENSITIES = new Set(['none', 'cloth', 'jelly', 'ear']);
/** More segments than this swing the last one too hard; split into chains instead. */
const PHYSICS_MAX_NODES = 4;

function parsePhysicsTerm(raw: unknown, field: string, kind: 'angle' | 'move'): PhysicsTerm {
  if (!isRecord(raw))
    throw new Error(`Invalid "${field}": expected an object with param or signal, and weight`);
  const allowed =
    kind === 'angle'
      ? ['param', 'signal', 'weight', 'center']
      : ['param', 'signal', 'weight', 'clamp', 'abs'];
  for (const key of Object.keys(raw)) {
    if (!allowed.includes(key)) {
      throw new Error(
        `Unknown key "${key}" in "${field}" (${kind} terms take ${allowed.join(', ')})`
      );
    }
  }
  if ((raw.param === undefined) === (raw.signal === undefined)) {
    throw new Error(`Invalid "${field}": give exactly one of "param" or "signal"`);
  }
  if (
    raw.param !== undefined &&
    (typeof raw.param !== 'string' || !PARAM_DEFINITION_BY_ID.has(raw.param))
  ) {
    throw new Error(`Unknown parameter ${JSON.stringify(raw.param)} in "${field}.param"`);
  }
  if (
    raw.signal !== undefined &&
    (typeof raw.signal !== 'string' || !PHYSICS_SIGNAL_SET.has(raw.signal))
  ) {
    throw new Error(
      `Unknown signal ${JSON.stringify(raw.signal)} in "${field}.signal"; expected one of ${PHYSICS_SIGNALS.join(', ')}`
    );
  }
  const weight = asNumber(raw.weight, `${field}.weight`);
  const term: Record<string, unknown> =
    raw.param !== undefined ? { param: raw.param, weight } : { signal: raw.signal, weight };
  if (raw.center !== undefined) term.center = asNumber(raw.center, `${field}.center`);
  if (raw.clamp !== undefined) {
    const clamp = asNumber(raw.clamp, `${field}.clamp`);
    if (!(clamp > 0))
      throw new Error(`Invalid "${field}.clamp": expected a positive number, got ${clamp}`);
    term.clamp = clamp;
  }
  if (raw.abs !== undefined) {
    if (typeof raw.abs !== 'boolean')
      throw new Error(`Invalid "${field}.abs": expected true or false`);
    term.abs = raw.abs;
  }
  return term as unknown as PhysicsTerm;
}

/**
 * Parses rig.json `physics` ({ chains: [...] }). Every problem is reported at once. A chain that
 * reads another chain's output must be listed after it.
 */
function parsePhysics(raw: unknown): PhysicsChainSpec[] | null {
  if (raw === undefined || raw === null) return null;
  if (!isRecord(raw))
    throw new Error('Invalid "physics" in rig.json: expected an object with "chains"');
  for (const key of Object.keys(raw)) {
    if (!PHYSICS_ROOT_KEYS.has(key)) throw new Error(`Unknown key "${key}" in "physics"`);
  }
  if (!Array.isArray(raw.chains)) throw new Error('Invalid "physics.chains": expected an array');
  const issues: RigIssue[] = [];
  if (raw.fps !== undefined && !(typeof raw.fps === 'number' && raw.fps >= 30 && raw.fps <= 120)) {
    issues.push({
      path: 'physics.fps',
      message: `"physics.fps": expected 30..120 steps per second, got ${JSON.stringify(raw.fps)}`,
    });
  }
  const fps = typeof raw.fps === 'number' && raw.fps >= 30 && raw.fps <= 120 ? raw.fps : 60;
  const maxEffectiveStiffness = 2 * fps * fps;
  const chains: PhysicsChainSpec[] = [];
  const ids = new Set<string>();
  const writtenBy = new Map<string, string>();
  raw.chains.forEach((rawChain: unknown, ci: number) => {
    const rawId = isRecord(rawChain) && typeof rawChain.id === 'string' ? rawChain.id : '';
    const field = `physics.chains[${ci}]`;
    const label = rawId ? `${field} (${rawId})` : field;
    collect(issues, label, () => {
      if (!isRecord(rawChain)) throw new Error(`Invalid "${field}": expected an object`);
      for (const key of Object.keys(rawChain)) {
        if (!PHYSICS_CHAIN_KEYS.has(key)) throw new Error(`Unknown key "${key}" in "${field}"`);
      }
      if (!rawId) throw new Error(`Invalid "${field}.id": expected a non-empty string`);
      if (ids.has(rawId)) throw new Error(`Duplicate physics chain id "${rawId}"`);
      ids.add(rawId);
      const chainIssues: RigIssue[] = [];
      if (
        !Array.isArray(rawChain.nodes) ||
        rawChain.nodes.length < 1 ||
        rawChain.nodes.length > PHYSICS_MAX_NODES
      ) {
        throw new Error(
          `Invalid "${field}.nodes": expected 1..${PHYSICS_MAX_NODES} segments, got ${
            Array.isArray(rawChain.nodes) ? rawChain.nodes.length : typeof rawChain.nodes
          }`
        );
      }
      const nodes: PhysicsNode[] = [];
      rawChain.nodes.forEach((rawNode: unknown, ni: number) => {
        const nf = `${field}.nodes[${ni}]`;
        collect(chainIssues, `${label}.nodes[${ni}]`, () => {
          if (!isRecord(rawNode)) throw new Error(`Invalid "${nf}": expected an object`);
          for (const key of Object.keys(rawNode)) {
            if (!(PHYSICS_NODE_KEYS as readonly string[]).includes(key)) {
              throw new Error(
                `Unknown key "${key}" in "${nf}" (segments take ${PHYSICS_NODE_KEYS.join(', ')})`
              );
            }
          }
          const n = Object.fromEntries(
            PHYSICS_NODE_KEYS.map((k) => [k, asNumber(rawNode[k], `${nf}.${k}`)])
          ) as unknown as PhysicsNode;
          if (!(n.length > 0))
            throw new Error(`Invalid "${nf}.length": expected > 0, got ${n.length}`);
          if (!(n.stiffness > 0))
            throw new Error(`Invalid "${nf}.stiffness": expected > 0, got ${n.stiffness}`);
          if (n.damping < 0)
            throw new Error(`Invalid "${nf}.damping": expected >= 0, got ${n.damping}`);
          if (n.reaction < 0 || n.reaction > 50)
            throw new Error(`Invalid "${nf}.reaction": expected 0..50, got ${n.reaction}`);
          nodes.push(n);
        });
      });
      const terms = (kind: 'angle' | 'move'): PhysicsTerm[] => {
        const list = rawChain[kind];
        if (list === undefined) return [];
        if (!Array.isArray(list)) {
          chainIssues.push({ path: `${label}.${kind}`, message: 'expected an array of terms' });
          return [];
        }
        const out: PhysicsTerm[] = [];
        list.forEach((t: unknown, ti: number) =>
          collect(chainIssues, `${label}.${kind}[${ti}]`, () =>
            out.push(parsePhysicsTerm(t, `${field}.${kind}[${ti}]`, kind))
          )
        );
        return out;
      };
      const angle = terms('angle');
      const move = terms('move');
      const springs = rawChain.springs ?? 'user';
      if (springs !== 'user' && springs !== 'fixed') {
        chainIssues.push({
          path: `${label}.springs`,
          message: `expected "user" or "fixed", got ${JSON.stringify(springs)}`,
        });
      }
      const mult = (key: 'stiffness' | 'damping'): number => {
        if (rawChain[key] === undefined) return 1;
        const v = typeof rawChain[key] === 'number' ? (rawChain[key] as number) : NaN;
        if (!(v > 0))
          chainIssues.push({
            path: `${label}.${key}`,
            message: `expected a positive multiplier, got ${JSON.stringify(rawChain[key])}`,
          });
        return v;
      };
      const stiffness = mult('stiffness');
      const damping = mult('damping');
      if (stiffness > 0 && damping > 0) {
        nodes.forEach((n, ni) => {
          const effK = (n.stiffness * stiffness) / Math.max(0.35, n.length);
          if (!(effK < maxEffectiveStiffness)) {
            chainIssues.push({
              path: `${label}.nodes[${ni}].stiffness`,
              message: `effective stiffness ${effK.toFixed(1)} must be < ${maxEffectiveStiffness} at ${fps} fps`,
            });
          }
          const effDamp = n.damping * damping;
          if (!(effDamp <= 60)) {
            chainIssues.push({
              path: `${label}.nodes[${ni}].damping`,
              message: `effective damping ${effDamp.toFixed(1)} must be <= 60`,
            });
          }
        });
      }
      const intensity = rawChain.intensity ?? 'none';
      if (typeof intensity !== 'string' || !PHYSICS_INTENSITIES.has(intensity)) {
        chainIssues.push({
          path: `${label}.intensity`,
          message: `expected one of ${[...PHYSICS_INTENSITIES].join(', ')}, got ${JSON.stringify(intensity)}`,
        });
      }
      if (
        rawChain.limit !== undefined &&
        !(typeof rawChain.limit === 'number' && rawChain.limit > 0)
      ) {
        chainIssues.push({
          path: `${label}.limit`,
          message: `expected a positive number, got ${JSON.stringify(rawChain.limit)}`,
        });
      }
      if (
        rawChain.mix !== undefined &&
        !(typeof rawChain.mix === 'number' && rawChain.mix >= 0 && rawChain.mix <= 1)
      ) {
        chainIssues.push({
          path: `${label}.mix`,
          message: `expected 0..1, got ${JSON.stringify(rawChain.mix)}`,
        });
      }
      if (rawChain.tuning !== undefined && rawChain.tuning !== 'hair') {
        chainIssues.push({
          path: `${label}.tuning`,
          message: `expected "hair" or nothing, got ${JSON.stringify(rawChain.tuning)}`,
        });
      }
      const outputs: PhysicsOutput[] = [];
      if (!Array.isArray(rawChain.outputs) || rawChain.outputs.length === 0) {
        chainIssues.push({ path: `${label}.outputs`, message: 'expected at least one output' });
      } else {
        rawChain.outputs.forEach((o: unknown, oi: number) => {
          collect(chainIssues, `${label}.outputs[${oi}]`, () => {
            const of = `${field}.outputs[${oi}]`;
            if (!isRecord(o)) throw new Error(`Invalid "${of}": expected { param, node }`);
            for (const key of Object.keys(o)) {
              if (key !== 'param' && key !== 'node' && key !== 'clamp')
                throw new Error(`Unknown key "${key}" in "${of}"`);
            }
            const def =
              typeof o.param === 'string' ? PARAM_DEFINITION_BY_ID.get(o.param) : undefined;
            if (!def)
              throw new Error(`Unknown parameter ${JSON.stringify(o.param)} in "${of}.param"`);
            if (!def.readOnlyPhysics) {
              throw new Error(
                `"${of}.param": ${def.id} is not a physics output parameter (physics only writes sway parameters)`
              );
            }
            const nodeIndex = o.node;
            const segments = (rawChain.nodes as unknown[]).length; // counted even if a segment is invalid
            if (
              !Number.isInteger(nodeIndex) ||
              (nodeIndex as number) < 0 ||
              (nodeIndex as number) >= segments
            ) {
              throw new Error(
                `Invalid "${of}.node": expected a segment index 0..${segments - 1}, got ${JSON.stringify(nodeIndex)}`
              );
            }
            const other = writtenBy.get(def.id);
            if (other)
              throw new Error(`"${of}.param": ${def.id} is already written by chain "${other}"`);
            writtenBy.set(def.id, rawId);
            const out: { param: string; node: number; clamp?: number } = {
              param: def.id,
              node: nodeIndex as number,
            };
            if (o.clamp !== undefined) {
              const clamp = asNumber(o.clamp, `${of}.clamp`);
              if (!(clamp > 0))
                throw new Error(
                  `Invalid "${of}.clamp": expected > 0, got ${JSON.stringify(o.clamp)}`
                );
              out.clamp = clamp;
            }
            outputs.push(out);
          });
        });
      }
      for (const t of [...angle, ...move]) {
        if (t.param && writtenBy.has(t.param) && writtenBy.get(t.param) !== rawId) continue; // written earlier: fine
        if (
          t.param &&
          PARAM_DEFINITION_BY_ID.get(t.param)?.readOnlyPhysics &&
          !writtenBy.has(t.param)
        ) {
          const later = (raw.chains as unknown[])
            .slice(ci + 1)
            .find(
              (c) =>
                isRecord(c) &&
                Array.isArray(c.outputs) &&
                c.outputs.some((o) => isRecord(o) && o.param === t.param)
            ) as Record<string, unknown> | undefined;
          if (later) {
            chainIssues.push({
              path: label,
              message: `reads ${t.param}, which chain "${String(later.id)}" writes; list "${String(later.id)}" before "${rawId}"`,
            });
          }
        }
      }
      if (chainIssues.length > 0) throw new RigValidationError(chainIssues);
      chains.push({
        id: rawId,
        nodes,
        angle,
        move,
        springs: springs as 'user' | 'fixed',
        stiffness,
        damping,
        intensity: intensity as PhysicsChainSpec['intensity'],
        ...(rawChain.tuning === 'hair' ? { tuning: 'hair' as const } : {}),
        ...(typeof rawChain.limit === 'number' ? { limit: rawChain.limit } : {}),
        ...(typeof rawChain.mix === 'number' ? { mix: rawChain.mix } : {}),
        outputs,
      });
    });
  });
  if (issues.length > 0) throw new RigValidationError(issues);
  return chains;
}

const EXPRESSION_KEYS = new Set(['id', 'name', 'nameZh', 'accent', 'description', 'params']);
const VISEME_IDS = ['REST', 'A', 'I', 'U', 'E', 'O'] as const;
const VISEME_KEYS = new Set(['id', 'label', 'kana', 'params']);

/** Parameter values of an expression or mouth shape: registered, settable, finite. */
function parsePoseParams(
  raw: unknown,
  field: string,
  issues: RigIssue[],
  label: string
): Record<string, number> {
  const out: Record<string, number> = {};
  if (!isRecord(raw) || Object.keys(raw).length === 0) {
    issues.push({ path: `${label}.params`, message: 'expected an object of parameter values' });
    return out;
  }
  for (const [id, value] of Object.entries(raw)) {
    const def = PARAM_DEFINITION_BY_ID.get(id);
    if (!def) {
      issues.push({ path: `${label}.params.${id}`, message: `unknown parameter "${id}"` });
      continue;
    }
    if (def.readOnlyPhysics) {
      issues.push({
        path: `${label}.params.${id}`,
        message: `${id} is written by physics; an expression cannot set it`,
      });
      continue;
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      issues.push({
        path: `${label}.params.${id}`,
        message: `expected a number, got ${JSON.stringify(value)}`,
      });
      continue;
    }
    out[id] = value;
  }
  return out;
}

/** rig.json `expressions`: the character's own expression list (order = hotkeys 1..9). */
function parseExpressions(raw: unknown): ExpressionPreset[] | null {
  if (raw === undefined || raw === null) return null;
  if (!Array.isArray(raw) || raw.length === 0)
    throw new Error('Invalid "expressions": expected a non-empty array');
  const issues: RigIssue[] = [];
  const out: ExpressionPreset[] = [];
  const ids = new Set<string>();
  raw.forEach((e: unknown, i: number) => {
    const rawId = isRecord(e) && typeof e.id === 'string' ? e.id : '';
    const label = rawId ? `expressions[${i}] (${rawId})` : `expressions[${i}]`;
    if (!isRecord(e)) {
      issues.push({ path: label, message: 'expected an object' });
      return;
    }
    for (const key of Object.keys(e)) {
      if (!EXPRESSION_KEYS.has(key))
        issues.push({
          path: label,
          message: `unknown key "${key}" (expressions take ${[...EXPRESSION_KEYS].join(', ')})`,
        });
    }
    if (!rawId) issues.push({ path: label, message: 'expected a non-empty "id"' });
    else if (ids.has(rawId))
      issues.push({ path: label, message: `duplicate expression id "${rawId}"` });
    ids.add(rawId);
    for (const key of ['name', 'nameZh'] as const) {
      if (typeof e[key] !== 'string' || (e[key] as string).length === 0)
        issues.push({ path: `${label}.${key}`, message: 'expected a non-empty string' });
    }
    if (
      e.accent !== undefined &&
      (typeof e.accent !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(e.accent))
    ) {
      issues.push({
        path: `${label}.accent`,
        message: `expected a colour like "#3BA0F2", got ${JSON.stringify(e.accent)}`,
      });
    }
    const params = parsePoseParams(e.params, `${label}.params`, issues, label);
    out.push({
      id: rawId,
      name: String(e.name ?? ''),
      nameZh: String(e.nameZh ?? ''),
      accent: typeof e.accent === 'string' ? e.accent : '#2E66E5',
      description: typeof e.description === 'string' ? e.description : '',
      params,
    } as ExpressionPreset);
  });
  if (issues.length > 0) throw new RigValidationError(issues);
  return out;
}

/** rig.json `visemes`: exactly the mouth shapes REST, A, I, U, E, O (buttons and lip sync use them). */
function parseVisemes(raw: unknown): VowelPreset[] | null {
  if (raw === undefined || raw === null) return null;
  if (!Array.isArray(raw))
    throw new Error('Invalid "visemes": expected an array of REST, A, I, U, E, O');
  const issues: RigIssue[] = [];
  const byId = new Map<string, VowelPreset>();
  raw.forEach((v: unknown, i: number) => {
    const rawId = isRecord(v) && typeof v.id === 'string' ? v.id : '';
    const label = rawId ? `visemes[${i}] (${rawId})` : `visemes[${i}]`;
    if (!isRecord(v)) {
      issues.push({ path: label, message: 'expected an object' });
      return;
    }
    for (const key of Object.keys(v)) {
      if (!VISEME_KEYS.has(key))
        issues.push({
          path: label,
          message: `unknown key "${key}" (visemes take ${[...VISEME_KEYS].join(', ')})`,
        });
    }
    if (!(VISEME_IDS as readonly string[]).includes(rawId)) {
      issues.push({
        path: label,
        message: `id must be one of ${VISEME_IDS.join(', ')}, got ${JSON.stringify(v.id)}`,
      });
    } else if (byId.has(rawId)) {
      issues.push({ path: label, message: `duplicate viseme "${rawId}"` });
    }
    const params = parsePoseParams(v.params, `${label}.params`, issues, label);
    byId.set(rawId, {
      id: rawId as VowelPreset['id'],
      label: typeof v.label === 'string' ? v.label : rawId,
      kana: typeof v.kana === 'string' ? v.kana : '',
      params,
    });
  });
  const missing = VISEME_IDS.filter((id) => !byId.has(id));
  if (missing.length > 0)
    issues.push({
      path: 'visemes',
      message: `missing ${missing.join(', ')}; all of ${VISEME_IDS.join(', ')} are needed`,
    });
  if (issues.length > 0) throw new RigValidationError(issues);
  return VISEME_IDS.map((id) => byId.get(id)!);
}

const BLEND_KEYS = new Set(['id', 'param', 'keys', 'deformers', 'parts', 'mirrorOf']);
/** The other-side twin of an id (eye_L <-> eye_R), or the id itself when there is none. */
function sideTwin(id: string, exists: (id: string) => boolean): string {
  const twin = id.replace(/_([LR])(?=_|$)/g, (_, s) => (s === 'L' ? '_R' : '_L'));
  return twin !== id && exists(twin) ? twin : id;
}

/**
 * rig.json `blends`: weighted differences on top of the main keyforms (see engine/blends.ts).
 * Forms are written like the target deformer's own keyforms (control points when it has a
 * control net, else lattice points; rotation deformers: one point plus angle/scale), keyed by
 * key index ("1", "2", ...); key 0 is the base and holds nothing. `mirrorOf` builds a blend as
 * the mirror image of an earlier one (parameter, deformers and parts map to their L/R twins).
 */
/** "armSwing": { in?, out?, keepInFrame? } (radians at ParamArm -1 / +1). */
function parseArmSwing(raw: unknown): ArmSwingConfig | null {
  if (raw === undefined || raw === null) return null;
  if (!isRecord(raw))
    throw new Error('expected { "in"?: radians, "out"?: radians, "keepInFrame"?: true }');
  const extra = Object.keys(raw).filter((k) => !['in', 'out', 'keepInFrame'].includes(k));
  if (extra.length)
    throw new Error(
      `unknown key ${extra.map((k) => `"${k}"`).join(', ')} (armSwing takes in, out, keepInFrame)`
    );
  const rad = (k: 'in' | 'out') => {
    if (raw[k] === undefined) return DEFAULT_ARM_SWING[k];
    const v = asNumber(raw[k], `armSwing.${k}`);
    if (v < 0 || v > 1.2)
      throw new Error(`"${k}": expected 0..1.2 radians (about 0..70 degrees), got ${v}`);
    return v;
  };
  if (raw.keepInFrame !== undefined && typeof raw.keepInFrame !== 'boolean')
    throw new Error('"keepInFrame": expected true or false');
  return { in: rad('in'), out: rad('out'), keepInFrame: raw.keepInFrame === true };
}

const GLUE_KEYS = new Set(['id', 'a', 'b', 'near', 'within', 'weight', 'strength', 'mirrorOf']);

/** "glue": [{ id, a, b, near, within?, weight?, strength? } | { id, mirrorOf }]. */
function parseGlue(
  raw: unknown,
  partList: readonly Live2DPartMeta[],
  mirrorAxisX: number
): RigGlue[] {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) throw new Error('Invalid "glue": expected an array');
  const partIds = new Set(partList.map((p) => p.id));
  const issues: RigIssue[] = [];
  const out: RigGlue[] = [];
  raw.forEach((g: unknown, gi: number) => {
    const rawId = isRecord(g) && typeof g.id === 'string' ? g.id : '';
    const label = rawId ? `glue[${gi}] (${rawId})` : `glue[${gi}]`;
    collect(issues, label, () => {
      if (!isRecord(g)) throw new Error('expected an object');
      const extra = Object.keys(g).filter((k) => !GLUE_KEYS.has(k));
      if (extra.length)
        throw new Error(
          `unknown key ${extra.map((k) => `"${k}"`).join(', ')} (glue takes ${[...GLUE_KEYS].join(', ')})`
        );
      if (!rawId) throw new Error('expected a non-empty "id"');
      if (out.some((o) => o.id === rawId)) throw new Error(`duplicate glue id "${rawId}"`);
      if (g.mirrorOf !== undefined) {
        const others = Object.keys(g).filter((k) => k !== 'id' && k !== 'mirrorOf');
        if (others.length)
          throw new Error(
            `a mirrored glue takes only id and mirrorOf; remove ${others.join(', ')}`
          );
        const src = out.find((o) => o.id === g.mirrorOf);
        if (!src)
          throw new Error(
            `"mirrorOf" must name a glue listed before it (without errors), got ${JSON.stringify(g.mirrorOf)}`
          );
        const has = (id: string) => partIds.has(id);
        let strength = src.strength;
        if (typeof strength !== 'number') {
          if (MIRROR_NEGATE.has(strength.param)) {
            const keys = strength.keys.map((k) => (k === 0 ? 0 : -k)).reverse();
            strength = { param: strength.param, keys, values: [...strength.values].reverse() };
          } else {
            strength = { ...strength, param: mirrorParam(strength.param) };
          }
        }
        const w = src.within;
        out.push({
          id: rawId,
          a: sideTwin(src.a, has),
          b: sideTwin(src.b, has),
          near: src.near,
          weight: src.weight,
          strength,
          mirrorOf: src.id,
          ...(w ? { within: { x: 2 * mirrorAxisX - w.x - w.w, y: w.y, w: w.w, h: w.h } } : {}),
        });
        return;
      }
      const a = typeof g.a === 'string' ? g.a : '',
        b = typeof g.b === 'string' ? g.b : '';
      if (!partIds.has(a)) throw new Error(`"a": no part ${JSON.stringify(g.a)}`);
      if (!partIds.has(b)) throw new Error(`"b": no part ${JSON.stringify(g.b)}`);
      if (a === b) throw new Error('"a" and "b" must be two different parts');
      const near = asNumber(g.near, `${label}.near`);
      if (!(near > 0 && near <= 50))
        throw new Error(`"near": expected a pairing distance in 0..50 px, got ${near}`);
      let within: RigGlue['within'];
      if (g.within !== undefined) {
        if (!Array.isArray(g.within) || g.within.length !== 4)
          throw new Error('"within": expected [x, y, w, h] in canvas px');
        const [x, y, w, h] = g.within.map((v: unknown, i: number) =>
          asNumber(v, `${label}.within[${i}]`)
        );
        if (!(w > 0 && h > 0)) throw new Error('"within": width and height must be positive');
        within = { x, y, w, h };
      }
      const weight = g.weight === undefined ? 0.5 : asNumber(g.weight, `${label}.weight`);
      if (weight < 0 || weight > 1)
        throw new Error(`"weight": expected 0..1 (share of "a"), got ${weight}`);
      let strength: number | GlueStrength = 1;
      if (typeof g.strength === 'number') {
        strength = g.strength;
        if (strength < 0 || strength > 1)
          throw new Error(`"strength": expected 0..1, got ${strength}`);
      } else if (g.strength !== undefined) {
        const st = g.strength;
        if (!isRecord(st))
          throw new Error('"strength": expected a number or { param, keys, values }');
        const def = typeof st.param === 'string' ? PARAM_DEFINITION_BY_ID.get(st.param) : undefined;
        if (!def)
          throw new Error(`"strength.param": unknown parameter ${JSON.stringify(st.param)}`);
        if (
          !Array.isArray(st.keys) ||
          !Array.isArray(st.values) ||
          st.keys.length < 2 ||
          st.keys.length !== st.values.length
        ) {
          throw new Error(
            '"strength": "keys" and "values" must be lists of the same length (at least 2)'
          );
        }
        const keys = st.keys.map((v: unknown, i: number) =>
          asNumber(v, `${label}.strength.keys[${i}]`)
        );
        for (let i = 1; i < keys.length; i++)
          if (!(keys[i] > keys[i - 1]))
            throw new Error(`"strength.keys" must ascend (${keys[i - 1]} then ${keys[i]})`);
        const values = st.values.map((v: unknown, i: number) => {
          const n = asNumber(v, `${label}.strength.values[${i}]`);
          if (n < 0 || n > 1) throw new Error(`"strength.values[${i}]": expected 0..1, got ${n}`);
          return n;
        });
        strength = { param: def.id, keys, values };
      }
      out.push({ id: rawId, a, b, near, weight, strength, ...(within ? { within } : {}) });
    });
  });
  if (issues.length > 0) throw new RigValidationError(issues);
  return out;
}

const BRUSH_KEYS = new Set(['at', 'r', 'move']);

/** One soft move brush: { at: [x, y], r: radius | [rx, ry], move: [dx, dy] } in canvas px. */
function parseBrush(
  raw: unknown,
  at: string,
  box: { x: number; y: number; w: number; h: number },
  maxAbsDelta: number
): VertexBrush {
  if (!isRecord(raw))
    throw new Error(`${at}: expected { "at": [x, y], "r": radius, "move": [dx, dy] }`);
  const extra = Object.keys(raw).filter((k) => !BRUSH_KEYS.has(k));
  if (extra.length)
    throw new Error(
      `${at}: unknown key ${extra.map((k) => `"${k}"`).join(', ')} (a brush takes at, r, move)`
    );
  const c = asPair(raw.at, `${at}.at`);
  const r: [number, number] = typeof raw.r === 'number' ? [raw.r, raw.r] : asPair(raw.r, `${at}.r`);
  if (!(r[0] > 0 && r[1] > 0 && r[0] <= 1000 && r[1] <= 1000))
    throw new Error(`${at}.r: expected a radius in 0..1000 px, got ${JSON.stringify(raw.r)}`);
  const move = asPair(raw.move, `${at}.move`);
  if (Math.abs(move[0]) > maxAbsDelta || Math.abs(move[1]) > maxAbsDelta)
    throw new Error(`${at}.move: ${move.join(', ')} is beyond ${maxAbsDelta} px`);
  // Nearest point of the part box to the centre must lie inside the ellipse.
  const nx = Math.max(box.x, Math.min(box.x + box.w, c[0])),
    ny = Math.max(box.y, Math.min(box.y + box.h, c[1]));
  if (((nx - c[0]) / r[0]) ** 2 + ((ny - c[1]) / r[1]) ** 2 >= 1) {
    throw new Error(
      `${at}: the brush at (${c.join(', ')}) r ${r.join('x')} does not reach the part (box ${box.x},${box.y} ${box.w}x${box.h})`
    );
  }
  return { at: c, r, move };
}

function parseBlends(
  raw: unknown,
  deformers: readonly Head9AxisDeformer[],
  partList: readonly Live2DPartMeta[],
  maxAbsDelta: number,
  mirrorAxisX: number
): RigBlend[] {
  const partById = new Map(partList.map((p) => [p.id, p]));
  const partIds: ReadonlySet<string> = new Set(partById.keys());
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) throw new Error('Invalid "blends": expected an array');
  const issues: RigIssue[] = [];
  const out: RigBlend[] = [];
  const defIndex = new Map(deformers.map((d, i) => [d.id, i]));
  const dims = (d: Head9AxisDeformer) => {
    const rotation = d.type === 'rotation';
    const lattice: [number, number] = rotation
      ? [1, 1]
      : d.lattice
        ? [d.lattice[0], d.lattice[1]]
        : [3, 3];
    const ctrl = d.control;
    const len = rotation ? 1 : (lattice[0] + 1) * (lattice[1] + 1);
    return { rotation, lattice, ctrl, len, authorLen: ctrl ? (ctrl[0] + 1) * (ctrl[1] + 1) : len };
  };
  const seen = new Set<string>();
  raw.forEach((b: unknown, bi: number) => {
    const rawId = isRecord(b) && typeof b.id === 'string' ? b.id : '';
    const label = rawId ? `blends[${bi}] (${rawId})` : `blends[${bi}]`;
    const ok = collect(issues, label, () => {
      if (!isRecord(b)) throw new Error('expected an object');
      const extra = Object.keys(b).filter((k) => !BLEND_KEYS.has(k));
      if (extra.length)
        throw new Error(
          `unknown key${extra.length > 1 ? 's' : ''} ${extra.map((k) => `"${k}"`).join(', ')} (blends take ${[...BLEND_KEYS].join(', ')})`
        );
      if (!rawId) throw new Error('expected a non-empty "id"');
      if (out.some((o) => o.id === rawId)) throw new Error(`duplicate blend id "${rawId}"`);
      if (b.mirrorOf !== undefined) {
        const others = Object.keys(b).filter((k) => k !== 'id' && k !== 'mirrorOf');
        if (others.length)
          throw new Error(
            `a mirrored blend takes only id and mirrorOf; remove ${others.join(', ')}`
          );
        const src = out.find((o) => o.id === b.mirrorOf);
        if (!src && seen.has(b.mirrorOf as string))
          throw new Error(`mirrors "${b.mirrorOf}", which has errors of its own (above)`);
        if (!src)
          throw new Error(
            `"mirrorOf" must name a blend listed before it, got ${JSON.stringify(b.mirrorOf)}`
          );
        if (MIRROR_NEGATE.has(src.param))
          throw new Error(`${src.param} changes sign under a mirror; write this blend out instead`);
        const targets: RigBlendDeformerTarget[] = src.deformers.map((t) => {
          const sd = deformers[t.deformer];
          const twinId = sideTwin(sd.id, (id) => defIndex.has(id));
          const td = deformers[defIndex.get(twinId)!];
          const a = dims(sd),
            c = dims(td);
          if (
            a.rotation !== c.rotation ||
            a.lattice[0] !== c.lattice[0] ||
            a.lattice[1] !== c.lattice[1]
          ) {
            throw new Error(`cannot mirror onto "${td.id}": its grid differs from "${sd.id}"`);
          }
          return {
            deformer: defIndex.get(twinId)!,
            keyforms: {
              ...t.keyforms,
              axes: [mirrorParam(src.param)],
              forms: t.keyforms.forms.map((f) =>
                f ? mirrorPose(f, a.lattice[0], a.lattice[1], a.rotation) : null
              ),
            },
          };
        });
        const parts: RigBlendPartTarget[] = src.parts.map((t) => {
          const part = sideTwin(t.part, (id) => partIds.has(id));
          if (t.shapes?.some((sh) => sh.offsets))
            throw new Error(
              `"${t.part}" has raw vertex offsets, which belong to its own mesh; write brushes to mirror it`
            );
          return t.shapes
            ? {
                part,
                opacity: [...t.opacity],
                shapes: t.shapes.map((sh) => ({ brushes: mirrorBrushes(sh.brushes, mirrorAxisX) })),
              }
            : { part, opacity: [...t.opacity] };
        });
        out.push({
          id: rawId,
          param: mirrorParam(src.param),
          keys: [...src.keys],
          deformers: targets,
          parts,
          mirrorOf: src.id,
        });
        return;
      }
      const def = typeof b.param === 'string' ? PARAM_DEFINITION_BY_ID.get(b.param) : undefined;
      if (!def) throw new Error(`unknown parameter ${JSON.stringify(b.param)} in "param"`);
      if (!Array.isArray(b.keys) || b.keys.length < 2)
        throw new Error('"keys" needs at least two values: the base and one more');
      const keys = b.keys.map((v: unknown, i: number) => asNumber(v, `${label}.keys[${i}]`));
      for (let i = 1; i < keys.length; i++)
        if (!(keys[i] > keys[i - 1]))
          throw new Error(`"keys" must ascend (${keys[i - 1]} then ${keys[i]})`);
      const keyIndex = (k: string, at: string): number => {
        const i = Number(k);
        if (!Number.isInteger(i) || i < 0 || i >= keys.length)
          throw new Error(`${at}: key index must be 1..${keys.length - 1}, got "${k}"`);
        if (i === 0)
          throw new Error(`${at}: key 0 (${keys[0]}) is the base and holds no difference`);
        return i;
      };
      const local: RigIssue[] = [];
      const targets: RigBlendDeformerTarget[] = [];
      if (b.deformers !== undefined) {
        if (!isRecord(b.deformers))
          throw new Error('"deformers" must be { "<deformer id>": { "<key index>": form } }');
        for (const [did, byKey] of Object.entries(b.deformers)) {
          const at = `${label}.deformers.${did}`;
          collect(local, at, () => {
            const di = defIndex.get(did);
            if (di === undefined) throw new Error(`no deformer "${did}"`);
            const d = deformers[di];
            const { rotation, lattice, ctrl, len, authorLen } = dims(d);
            if (!isRecord(byKey)) throw new Error('expected { "<key index>": form }');
            const forms: (KeyformPose | null)[] = keys.map(() => null);
            forms[0] = rotation
              ? { dx: [0], dy: [0] }
              : { dx: new Array(len).fill(0), dy: new Array(len).fill(0) };
            for (const [k, f] of Object.entries(byKey)) {
              const i = keyIndex(k, `${at}.${k}`);
              const pose = readPose(
                f,
                `${at}.${k}`,
                maxAbsDelta,
                authorLen,
                rotation,
                ctrl ? len : 0
              );
              forms[i] = ctrl
                ? expandKeyforms(
                    { axes: [def.id], keys: [[0]], defaults: [0], forms: [pose] },
                    lattice[0],
                    lattice[1],
                    ctrl[0],
                    ctrl[1]
                  ).forms[0]
                : pose;
            }
            targets.push({
              deformer: di,
              keyforms: { axes: [def.id], keys: [keys], defaults: [keys[0]], forms },
            });
          });
        }
      }
      const parts: RigBlendPartTarget[] = [];
      if (b.parts !== undefined) {
        if (!isRecord(b.parts))
          throw new Error(
            '"parts" must be { "<part id>": { "<key index>": { "opacity"?, "brushes"? } } }'
          );
        for (const [pid, byKey] of Object.entries(b.parts)) {
          const at = `${label}.parts.${pid}`;
          collect(local, at, () => {
            const pm = partById.get(pid);
            if (!pm) throw new Error(`no part "${pid}"`);
            if (!isRecord(byKey))
              throw new Error(
                'expected { "<key index>": { "opacity"?, "brushes"?, "idx"/"dx"/"dy"? }, "mesh"?: hash }'
              );
            const opacity = keys.map(() => 0);
            const shapes: VertexShape[] = keys.map(() => ({ brushes: [] }));
            let hasShape = false,
              hasOffsets = false;
            const meshHash = byKey.mesh;
            for (const [k, v] of Object.entries(byKey)) {
              if (k === 'mesh') continue;
              const i = keyIndex(k, `${at}.${k}`);
              const fields = ['opacity', 'brushes', 'idx', 'dx', 'dy'];
              if (
                !isRecord(v) ||
                Object.keys(v).some((x) => !fields.includes(x)) ||
                !Object.keys(v).length
              ) {
                throw new Error(
                  `${at}.${k}: expected { "opacity"?: difference, "brushes"?: [...], "idx"/"dx"/"dy"?: raw offsets }`
                );
              }
              if (v.opacity !== undefined) {
                const o = asNumber(v.opacity, `${at}.${k}.opacity`);
                if (o < -1 || o > 1)
                  throw new Error(`${at}.${k}.opacity: expected a difference in -1..1, got ${o}`);
                opacity[i] = o;
              }
              let brushes: VertexBrush[] = [];
              if (v.brushes !== undefined) {
                if (!Array.isArray(v.brushes) || !v.brushes.length)
                  throw new Error(`${at}.${k}.brushes: expected a non-empty list`);
                brushes = v.brushes.map((br: unknown, bi2: number) =>
                  parseBrush(br, `${at}.${k}.brushes[${bi2}]`, pm.bounds, maxAbsDelta)
                );
                hasShape = true;
              }
              let offsets: VertexShape['offsets'];
              if (v.idx !== undefined || v.dx !== undefined || v.dy !== undefined) {
                if (!pm.mesh)
                  throw new Error(
                    `${at}.${k}: raw offsets need a custom mesh on "${pid}"; use brushes on a grid part`
                  );
                if (meshHash !== pm.mesh.hash) {
                  throw new Error(
                    `${at}: raw offsets were written against mesh ${JSON.stringify(meshHash)}, but "${pid}" has mesh "${pm.mesh.hash}"; set "mesh" to it after checking the offsets still fit`
                  );
                }
                const n = pm.mesh.vertices.length / 2;
                const idx = v.idx,
                  dx = v.dx,
                  dy = v.dy;
                if (
                  !Array.isArray(idx) ||
                  !Array.isArray(dx) ||
                  !Array.isArray(dy) ||
                  idx.length !== dx.length ||
                  idx.length !== dy.length ||
                  !idx.length
                ) {
                  throw new Error(
                    `${at}.${k}: "idx", "dx" and "dy" must be lists of the same length`
                  );
                }
                if (
                  !idx.every(
                    (x) => Number.isInteger(x) && (x as number) >= 0 && (x as number) < n
                  ) ||
                  new Set(idx).size !== idx.length
                ) {
                  throw new Error(`${at}.${k}.idx: expected distinct vertex indices below ${n}`);
                }
                const nums = (a: unknown[], f: string) =>
                  a.map((x, q) => {
                    const val = asNumber(x, `${at}.${k}.${f}[${q}]`);
                    if (Math.abs(val) > maxAbsDelta)
                      throw new Error(`${at}.${k}.${f}[${q}]: ${val} is beyond ${maxAbsDelta} px`);
                    return val;
                  });
                offsets = { idx: idx as number[], dx: nums(dx, 'dx'), dy: nums(dy, 'dy') };
                hasShape = hasOffsets = true;
              }
              shapes[i] = offsets ? { brushes, offsets } : { brushes };
            }
            if (meshHash !== undefined && !hasOffsets)
              throw new Error(`${at}: "mesh" is only for raw offsets (idx/dx/dy)`);
            parts.push(
              hasShape
                ? {
                    part: pid,
                    opacity,
                    shapes,
                    ...(hasOffsets ? { meshHash: meshHash as string } : {}),
                  }
                : { part: pid, opacity }
            );
          });
        }
      }
      if (local.length) throw new RigValidationError(local);
      if (!targets.length && !parts.length)
        throw new Error('changes nothing: add "deformers" or "parts"');
      out.push({ id: rawId, param: def.id, keys, deformers: targets, parts });
    });
    if (rawId && !ok) seen.add(rawId);
  });
  if (issues.length > 0) throw new RigValidationError(issues);
  return out;
}

/** What a rig may write in its `head9Axis` block. */
const HEAD_TURN_KEYS: readonly string[] = [
  'version',
  'parallaxScale',
  'interpolation',
  'deformers',
];
/**
 * Earlier engines also read per-group and per-part pose grids from that block. This one turns a
 * head by its deformer tree, or failing that by the built-in parallax, and passes over those two.
 */
const HEAD_TURN_KEYS_PASSED_OVER: readonly string[] = ['groups', 'parts'];
const DEFORMER_META_KEYS = new Set([
  'id',
  'name',
  'parent',
  'parts',
  'bounds',
  'lattice',
  'type',
  'origin',
]);

/**
 * The rig's `head9Axis` block: how much built-in parallax to keep (`parallaxScale`) and, in rigs
 * written before deformers moved to the top level, the deformer tree. With top-level deformers
 * and no block, the rig still gets a config, so the deformers run.
 */
function readHeadTurn(
  raw: unknown,
  parts: readonly Live2DPartMeta[],
  canvasWidth: number,
  canvasHeight: number,
  topDeformers: Head9AxisDeformer[] | null
): HeadTurnConfig | null {
  if (raw === undefined || raw === null || raw === false) {
    return topDeformers ? { version: 1, parallaxScale: 1, deformers: topDeformers } : null;
  }
  if (!isRecord(raw))
    throw new Error('"head9Axis" in rig.json must be an object, or false / null for none');
  const stray = Object.keys(raw).find(
    (key) => !HEAD_TURN_KEYS.includes(key) && !HEAD_TURN_KEYS_PASSED_OVER.includes(key)
  );
  if (stray !== undefined)
    throw new Error(`"head9Axis" has a key this engine does not read: "${stray}"`);
  if (!(raw.version === undefined || raw.version === 1)) {
    throw new Error(
      `"head9Axis.version" is ${JSON.stringify(raw.version)}; this engine reads version 1`
    );
  }
  let parallaxScale = 1;
  if (raw.parallaxScale !== undefined) {
    parallaxScale = asNumber(raw.parallaxScale, 'head9Axis.parallaxScale');
    if (!(parallaxScale >= 0 && parallaxScale <= 1))
      throw new Error('"head9Axis.parallaxScale" must be from 0 to 1');
  }
  if (
    raw.interpolation !== undefined &&
    raw.interpolation !== 'linear' &&
    raw.interpolation !== 'extended'
  ) {
    throw new Error('Invalid "head9Axis.interpolation": expected "linear" or "extended"');
  }
  if (raw.interpolation === 'extended' && topDeformers) {
    throw new Error(
      'Invalid "head9Axis.interpolation": it applies to head9Axis.deformers only; with top-level deformers write "interpolation" in each deformer\'s keyforms'
    );
  }
  const legacyInterpolation = raw.interpolation === 'extended' ? ('extended' as const) : undefined;

  const maxAbsDelta = 2 * Math.max(canvasWidth, canvasHeight);
  const partById = new Map<string, Live2DPartMeta>();
  for (const part of parts) partById.set(part.id, part);

  if (raw.deformers !== undefined && topDeformers) {
    throw new Error(
      'Invalid rig.json: write deformers either at the top level ("deformers") or in "head9Axis.deformers", not both'
    );
  }
  const deformers: Head9AxisDeformer[] =
    topDeformers ??
    (raw.deformers !== undefined
      ? parseDeformerList(
          raw.deformers,
          'head9Axis.deformers',
          partById,
          maxAbsDelta,
          'legacy',
          0,
          legacyInterpolation
        )
      : []);

  // Nothing for the head to turn by: the rig gets the built-in turning, as if it had no block.
  if (deformers.length === 0) return null;
  return { version: 1, parallaxScale, deformers };
}

/** Everything about the head's deformers that changes what is drawn, as one string for the rig's hash. */
function headTurnFingerprint(cfg: HeadTurnConfig | null): string {
  if (!cfg) return 'no-head-turn';
  return JSON.stringify([
    cfg.parallaxScale,
    (cfg.deformers ?? []).map((d) => [
      d.id,
      d.parent ?? null,
      d.parts,
      d.bounds,
      d.type ?? 'warp',
      d.lattice ?? null,
      d.origin ?? null,
      d.control ?? null,
      d.keyforms ?? null,
      d.controlKeyforms ?? null,
    ]),
  ]);
}

/** One part's share of the rig's hash: whatever about it changes what is drawn. */
const VALID_GRIP_KEYS = new Set(['part', 'at', 'at2', 'part2', 'mode']);
const VALID_GRIP_MODES = new Set<PartGripMode>(['blend', 'rigid', 'pendulum']);
const VALID_Z_ANCHOR_KEYS = new Set(['above', 'below']);

function partFingerprint(p: Live2DPartMeta): string {
  return `${p.id}:${p.group}:${p.zIndex}:${p.bounds.x},${p.bounds.y},${p.bounds.w},${p.bounds.h}:${p.pivot[0].toFixed(1)},${p.pivot[1].toFixed(1)}:${p.meshCols}x${p.meshRows}:${p.src}:${p.clipBy ?? ''}${p.clipInvert ? ':inv' : ''}${p.maskOnly ? ':maskonly' : ''}${p.ledGlow === undefined ? '' : ':led(' + Number(p.ledGlow) + ')'}${p.blend ? `:${p.blend}` : ''}${p.roleAs ? `:as(${p.roleAs})` : ''}${p.grip ? `:${p.grip.part}@${p.grip.at.join(',')}${p.grip.mode ? `:${p.grip.mode}` : ''}${p.grip.at2 ? `@2(${p.grip.part2 ?? p.grip.part}@${p.grip.at2.join(',')})` : ''}` : ''}${p.zAnchor ? `:za(${p.zAnchor.above ?? ''}|${p.zAnchor.below ?? ''})` : ''}${p.angleOpacity ? `:ao(${JSON.stringify(p.angleOpacity)})` : ''}${p.role ? `:r(${p.role})` : ''}${p.side ? `:s(${p.side})` : ''}${p.mesh ? `:m(${p.mesh.hash})` : ''}${p.drape ? `:d(${p.drape.cols}x${p.drape.rows}:${p.drape.amp ?? ''}:${p.drape.weights.reduce((h, w, k) => (h * 31 + Math.round(w * 255) + k) % 1000000007, 7)})` : ''}${p.followBody ? `:fb(${p.followBody})` : ''}${p.headAnchor ? `:ha(${p.headAnchor.kind}@${p.headAnchor.at.join(',')})` : ''}${p.strandGroup !== undefined ? `:sg(${p.strandGroup})` : ''}${p.globeLayer ? `:gl(${p.globeLayer})` : ''}${p.strand ? `:st(${JSON.stringify(p.strand)})` : ''}${p.hairMode ? `:hm(${p.hairMode})` : ''}${p.swing ? `:sw(${JSON.stringify(p.swing)})` : ''}${p.rideHead ? ':rh' : ''}${p.visible ? '' : ':hid'}${p.opacity === 1 ? '' : `:op(${p.opacity})`}`;
}

/** What the loaded rig offers, for the viewer to show the matching switches: read from its part names and sections. */
export function deriveRigCapabilities(
  parts: readonly Live2DPartMeta[],
  bust: RigBustConfig | null = null,
  headTurn: HeadTurnConfig | null = null,
  expressions: readonly ExpressionPreset[] | null = null,
  blends: readonly RigBlend[] = []
): RigCapabilities {
  const ears = parts.filter((part) => resolveRole(part).role === 'cat_ear');
  const glowPreset = expressions?.some((expr) => Number.isFinite(expr.params.ParamCatEarGlow));
  return {
    ledGlow:
      parts.some((part) => part.ledGlow === true) ||
      (Boolean(glowPreset) && ears.some((part) => part.ledGlow !== false)),
    whaleTail: parts.some((part) => resolveRole(part).role === 'whale_tail'),
    headFins: parts.some((part) => resolveRole(part).role === 'head_fin'),
    catEars: ears.length > 0,
    starryEyes: parts.some((part) => part.id.endsWith('_starry')),
    eyeHeart: blends.some((b) => b.param === 'ParamEyeHeart'),
    pose: blends.some((b) => b.param === 'ParamPose'),
    poseB: blends.some((b) => b.param === 'ParamPoseB'),
    bust: bust !== null && bust.amount > 0,
    head9Axis: headTurn !== null || parts.some((part) => part.angleOpacity !== undefined),
  };
}

/**
 * A package that was asked for by a moving ref (a branch, say), and the fixed address its files
 * were fetched from.
 */
type RemoteRigRebindConfig = Readonly<{
  owner: string;
  repo: string;
  /** The ref as the package was asked for, e.g. "main". */
  floatingRef: string;
  /** The repository's root at the commit that was fetched, e.g. "https://cdn.jsdelivr.net/gh/o/r@<sha>". */
  targetRepoBaseUrl: string;
}>;

export interface ParseRigOptions {
  /** When loading a remote GitHub character rig, resolves relative part paths against this HTTPS CDN base URL. */
  assetBaseUrl?: string;
  /** Maximum number of parts allowed (guards client GPU memory for untrusted remote rigs). */
  maxParts?: number;
  /** Maximum canvas width/height allowed. */
  maxCanvasDim?: number;
  /** For a package asked for by a moving ref: add "?v=<rig hash>" to its own part images (see tagOwnPartUrls). */
  cacheTagByRigHash?: boolean;
  /** For a package asked for by a moving ref: part URLs that name that ref are pointed at the commit that was fetched. */
  rebindSameRepoFloatingUrls?: RemoteRigRebindConfig;
}

const REMOTE_SAFE_PART_PATH_RE = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*\.(?:png|webp)$/i;

const withoutTrailingSlashes = (text: string): string => text.replace(/\/+$/, '');

function urlOrNull(text: string): URL | null {
  try {
    return new URL(text);
  } catch {
    return null;
  }
}

/** The two places a remote rig's images may be served from: GitHub's raw file host, and jsDelivr's mirror of GitHub. */
function githubFileHost(url: URL): 'raw' | 'jsdelivr' | null {
  if (url.protocol !== 'https:') return null;
  if (url.hostname === 'raw.githubusercontent.com') return 'raw';
  if (url.hostname === 'cdn.jsdelivr.net' && url.pathname.startsWith('/gh/')) return 'jsdelivr';
  return null;
}

/**
 * A part URL that names this package's own repository at its moving ref, pointed instead at the
 * commit that was fetched. Null for any other URL. Owner and repository are compared without
 * regard to case, the ref exactly.
 */
function pinToFetchedCommit(url: URL, pin: RemoteRigRebindConfig): string | null {
  const root = withoutTrailingSlashes(pin.targetRepoBaseUrl);
  const rootUrl = urlOrNull(root);
  if (!pin.floatingRef || !rootUrl || !githubFileHost(rootUrl)) return null;

  // Where the repository's files start on each host, and the ways the ref may be written there.
  const repo = `${pin.owner.toLowerCase()}/${pin.repo.toLowerCase()}`;
  let lead: string;
  let refForms: readonly string[];
  if (url.hostname === 'raw.githubusercontent.com') {
    lead = `/${repo}/`;
    refForms = ['', 'refs/heads/', 'refs/tags/'];
  } else if (url.hostname === 'cdn.jsdelivr.net') {
    lead = `/gh/${repo}@`;
    refForms = [''];
  } else {
    return null;
  }
  if (url.pathname.slice(0, lead.length).toLowerCase() !== lead) return null;

  const afterRepo = url.pathname.slice(lead.length);
  for (const form of refForms) {
    const refPart = `${form}${pin.floatingRef}/`;
    if (!afterRepo.startsWith(refPart)) continue;
    const file = afterRepo.slice(refPart.length);
    return file && !file.startsWith('/') && !file.includes('//') ? `${root}/${file}` : null;
  }
  return null;
}

/**
 * Where a remote rig's part image is fetched from. A remote rig is not trusted, so a part's `src`
 * may only be a relative path to a PNG or WebP inside the package, or an https URL on one of the
 * two GitHub file hosts.
 */
function remotePartUrl(
  rawSrc: string,
  assetBaseUrl: string,
  rebind: RemoteRigRebindConfig | undefined
): string {
  const trimmed = rawSrc.trim();
  if (trimmed.includes('..') || trimmed.includes('\\')) {
    throw new Error(`Unsafe remote part path: "${rawSrc}"`);
  }
  if (/^https?:\/\//i.test(trimmed)) {
    const url = urlOrNull(trimmed);
    if (!url) throw new Error(`Invalid remote part URL: "${rawSrc}"`);
    if (!githubFileHost(url) || !/\.(?:png|webp)$/i.test(url.pathname)) {
      throw new Error(`Disallowed remote part URL: "${rawSrc}"`);
    }
    return (rebind && pinToFetchedCommit(url, rebind)) || trimmed;
  }

  let rel = trimmed.replace(/^\.\//, '');
  if (rel.startsWith('/')) {
    throw new Error(`Absolute path not allowed in remote rig: "${rawSrc}"`);
  }
  // Support rigs copied from local `./model/parts/...` or `./characters/<id>/parts/...`
  const partsIdx = rel.indexOf('parts/');
  if (partsIdx > 0 && !rel.startsWith('parts/')) {
    rel = rel.slice(partsIdx);
  }
  if (!REMOTE_SAFE_PART_PATH_RE.test(rel)) {
    throw new Error(`Invalid remote part asset path: "${rawSrc}"`);
  }
  return `${withoutTrailingSlashes(assetBaseUrl)}/${rel}`;
}

/**
 * Adds "?v=<hash>" to the part images the rig's own package serves, so that a browser never pairs
 * a new rig.json with images it cached for an older one on the same branch. Images hosted
 * elsewhere, and URLs that already carry a query or a fragment, are left as they are.
 */
function tagOwnPartUrls(
  parts: Live2DPartMeta[],
  hash: string,
  ownRoots: readonly (string | undefined)[]
): void {
  const prefixes: string[] = [];
  for (const root of ownRoots) {
    if (root) prefixes.push(`${withoutTrailingSlashes(root)}/`);
  }
  for (const part of parts) {
    if (/[?#]/.test(part.src)) continue;
    if (prefixes.some((prefix) => part.src.startsWith(prefix))) part.src = `${part.src}?v=${hash}`;
  }
}

/**
 * Boundary parser for external rig.json payloads.
 * Accepts schema:2 (explicit pixel coordinates) and transparently normalizes legacy schema:1 rigs
 * so internal engine code never guesses pixel vs normalized units.
 */
/** Current rig.json data format (see parseRigManifest). */
const RIG_FORMAT = 4;

export function parseRigManifest(
  raw: unknown,
  packId: CharacterId,
  options?: ParseRigOptions
): ParsedRigManifest {
  if (!isRecord(raw)) {
    throw new Error('rig.json root must be an object');
  }

  // Rig data format: 4 = keyform deformers, roles, physics / expressions / visemes as data,
  // mirroring. Absent = an older rig, read as before. Anything else is from a newer studio.
  if (raw.format !== undefined && raw.format !== RIG_FORMAT) {
    throw new Error(
      `rig.json "format" is ${JSON.stringify(raw.format)}; this player reads format ${RIG_FORMAT} (or rigs without "format")`
    );
  }
  const schema = raw.schema === 2 ? 2 : 1;
  const modelName = asString(raw.modelName, 'modelName');
  const version = typeof raw.version === 'string' && raw.version.length > 0 ? raw.version : '1.0.0';
  const canvasWidth = asNumber(raw.canvasWidth, 'canvasWidth');
  const canvasHeight = asNumber(raw.canvasHeight, 'canvasHeight');

  if (canvasWidth <= 0 || canvasHeight <= 0) {
    throw new Error('rig.json canvas dimensions must be positive');
  }
  if (
    options?.maxCanvasDim &&
    (canvasWidth > options.maxCanvasDim || canvasHeight > options.maxCanvasDim)
  ) {
    throw new Error(`rig.json canvas dimensions exceed limit (${options.maxCanvasDim}px)`);
  }

  let faceTurnHairModel: FaceTurnHairModel | undefined;
  if (isRecord(raw.faceTurn) && raw.faceTurn.hairModel !== undefined) {
    if (raw.faceTurn.hairModel !== 'keyform' && raw.faceTurn.hairModel !== 'analytic') {
      throw new Error(
        `Invalid faceTurn.hairModel "${String(raw.faceTurn.hairModel)}" in rig.json (expected "keyform" or "analytic")`
      );
    }
    faceTurnHairModel = raw.faceTurn.hairModel;
  }

  let faceTurn: RigFaceTurnConfig | undefined;
  if (raw.faceTurn !== undefined && raw.faceTurn !== null) {
    if (!isRecord(raw.faceTurn)) {
      throw new Error('Invalid faceTurn in rig.json: expected an object');
    }
    const chinHeight = asNumber(raw.faceTurn.chinHeight, 'faceTurn.chinHeight');
    if (chinHeight < 0.5 || chinHeight > 1.5) {
      throw new Error('Invalid faceTurn.chinHeight in rig.json (expected 0.5..1.5)');
    }
    faceTurn = {
      chinHeight,
      neckJoin:
        raw.faceTurn.neckJoin === undefined
          ? undefined
          : asPair(raw.faceTurn.neckJoin, 'faceTurn.neckJoin'),
      shape: parseFaceTurnShape(raw.faceTurn.shape),
      place: parseFaceTurnPlace(raw.faceTurn.place),
      ...(typeof raw.faceTurn.fairOutline === 'number' &&
        raw.faceTurn.fairOutline > 0 && {
          fairOutline: Math.min(1, raw.faceTurn.fairOutline),
        }),
      ...(faceTurnHairModel !== undefined && {
        hairModel: faceTurnHairModel,
      }),
    };
  }

  let headRange: RigHeadRangeConfig | undefined;
  if (raw.headRange !== undefined) {
    if (!isRecord(raw.headRange)) throw new Error('Invalid headRange in rig.json');
    for (const key of Object.keys(raw.headRange)) {
      if (key !== 'x' && key !== 'y' && key !== 'z') {
        throw new Error(`Unknown key "${key}" in "headRange"`);
      }
    }
    const rx = raw.headRange.x === undefined ? 1 : asNumber(raw.headRange.x, 'headRange.x');
    const ry = raw.headRange.y === undefined ? 1 : asNumber(raw.headRange.y, 'headRange.y');
    const rz = raw.headRange.z === undefined ? 1 : asNumber(raw.headRange.z, 'headRange.z');
    if (rx < 0.1 || rx > 1.5 || ry < 0.1 || ry > 1.5 || rz < 0.1 || rz > 1.5) {
      throw new Error('Invalid headRange scale values in rig.json (expected 0.1..1.5)');
    }
    headRange = { x: rx, y: ry, z: rz };
  }

  let hairHang: number | undefined;
  if (raw.hairHang !== undefined) {
    const h = asNumber(raw.hairHang, 'hairHang');
    if (h < 0 || h > 1) {
      throw new Error('Invalid hairHang value in rig.json (expected 0..1)');
    }
    hairHang = h;
  }

  let jawMesh: RigJawMeshConfig | undefined;
  if (raw.jawMesh !== undefined) {
    if (!isRecord(raw.jawMesh)) throw new Error('Invalid jawMesh in rig.json');
    for (const key of Object.keys(raw.jawMesh)) {
      if (key !== 'dropPx' && key !== 'pivotY' && key !== 'width' && key !== 'bottomY') {
        throw new Error(`Unknown key "${key}" in "jawMesh"`);
      }
    }
    const dropPx = asNumber(raw.jawMesh.dropPx, 'jawMesh.dropPx');
    const pivotY = asNumber(raw.jawMesh.pivotY, 'jawMesh.pivotY');
    const width = asNumber(raw.jawMesh.width, 'jawMesh.width');
    const bottomY =
      raw.jawMesh.bottomY === undefined
        ? undefined
        : asNumber(raw.jawMesh.bottomY, 'jawMesh.bottomY');
    if (
      dropPx < 0 ||
      dropPx > 80 ||
      pivotY < 0 ||
      pivotY > canvasHeight ||
      width < 20 ||
      width > canvasWidth ||
      (bottomY !== undefined && (bottomY <= pivotY || bottomY > canvasHeight))
    ) {
      throw new Error('Invalid jawMesh bounds in rig.json');
    }
    jawMesh = { dropPx, pivotY, width, ...(bottomY !== undefined ? { bottomY } : {}) };
  }

  const mouth = raw.mouth === undefined ? undefined : parseMouthProfile(raw.mouth);

  const rawHead = asPair(raw.headPivot, 'headPivot');
  const headPivot: [number, number] =
    schema === 2 ? rawHead : toCanvasPixels(rawHead, canvasWidth, canvasHeight);

  const rawNeck = raw.neckPivot ? asPair(raw.neckPivot, 'neckPivot') : null;
  const neckPivot: [number, number] = rawNeck
    ? schema === 2
      ? rawNeck
      : toCanvasPixels(rawNeck, canvasWidth, canvasHeight)
    : [canvasWidth * 0.5, canvasHeight * 0.358];

  const rawEyeL = asPair(raw.eyeLCenter, 'eyeLCenter');
  const rawEyeR = asPair(raw.eyeRCenter, 'eyeRCenter');
  const rawMouth = asPair(raw.mouthCenter, 'mouthCenter');

  const eyeLCenter: [number, number] =
    schema === 2 ? rawEyeL : toCanvasPixels(rawEyeL, canvasWidth, canvasHeight);
  const eyeRCenter: [number, number] =
    schema === 2 ? rawEyeR : toCanvasPixels(rawEyeR, canvasWidth, canvasHeight);
  const mouthCenter: [number, number] =
    schema === 2 ? rawMouth : toCanvasPixels(rawMouth, canvasWidth, canvasHeight);

  if (!Array.isArray(raw.parts) || raw.parts.length === 0) {
    throw new Error('rig.json must include a non-empty parts array');
  }
  if (options?.maxParts && raw.parts.length > options.maxParts) {
    throw new Error(
      `rig.json parts count (${raw.parts.length}) exceeds limit (${options.maxParts})`
    );
  }

  const legacyLocalPivots = schema === 1 && (rawHead[0] > 1.5 || rawHead[1] > 1.5);

  const parts: Live2DPartMeta[] = raw.parts.map((entry, idx) => {
    if (!isRecord(entry)) {
      throw new Error(`Invalid part entry at index ${idx}`);
    }
    const id = asString(entry.id, `parts[${idx}].id`);
    const name = typeof entry.name === 'string' && entry.name ? entry.name : id;
    const nameZh = typeof entry.nameZh === 'string' && entry.nameZh ? entry.nameZh : name;
    const groupRaw = asString(entry.group, `parts[${idx}].group`) as Live2DPartMeta['group'];
    if (!VALID_GROUPS.has(groupRaw)) {
      throw new Error(`Invalid part group "${groupRaw}" on "${id}"`);
    }
    let zAnchor: PartZAnchor | undefined;
    if (entry.zAnchor !== undefined) {
      if (!isRecord(entry.zAnchor)) {
        throw new Error(`Invalid zAnchor on part "${id}": expected an object`);
      }
      for (const key of Object.keys(entry.zAnchor)) {
        if (!VALID_Z_ANCHOR_KEYS.has(key)) {
          throw new Error(`Invalid zAnchor on part "${id}": unknown key "${key}"`);
        }
      }
      const above =
        entry.zAnchor.above !== undefined
          ? asString(entry.zAnchor.above, `parts[${idx}].zAnchor.above`)
          : undefined;
      const below =
        entry.zAnchor.below !== undefined
          ? asString(entry.zAnchor.below, `parts[${idx}].zAnchor.below`)
          : undefined;
      if (above === undefined && below === undefined) {
        throw new Error(`Invalid zAnchor on part "${id}": expected "above" and/or "below"`);
      }
      if (above === id || below === id) {
        throw new Error(`Invalid zAnchor on part "${id}": target must be distinct from the part`);
      }
      if (above !== undefined && above === below) {
        throw new Error(`Invalid zAnchor on part "${id}": "above" and "below" must be distinct`);
      }
      zAnchor = {
        ...(above !== undefined ? { above } : {}),
        ...(below !== undefined ? { below } : {}),
      };
    }

    const zIndex =
      entry.zIndex === undefined && zAnchor !== undefined
        ? Number.NaN
        : asNumber(entry.zIndex, `parts[${idx}].zIndex`);
    const rawPivot = asPair(entry.pivot, `parts[${idx}].pivot`);
    const meshCols = asNumber(entry.meshCols, `parts[${idx}].meshCols`);
    const meshRows = asNumber(entry.meshRows, `parts[${idx}].meshRows`);
    if (
      !Number.isInteger(meshCols) ||
      meshCols < 1 ||
      !Number.isInteger(meshRows) ||
      meshRows < 1 ||
      (meshCols + 1) * (meshRows + 1) > 65535
    ) {
      throw new Error(
        `Invalid mesh grid ${meshCols}x${meshRows} on part "${id}": expected positive integers with (meshCols + 1) * (meshRows + 1) <= 65535`
      );
    }
    const rawPartSrc = asString(entry.src, `parts[${idx}].src`);
    let src = rawPartSrc;
    if (options?.assetBaseUrl) {
      src = remotePartUrl(rawPartSrc, options.assetBaseUrl, options.rebindSameRepoFloatingUrls);
    }

    if (!isRecord(entry.bounds)) {
      throw new Error(`Invalid bounds on part "${id}"`);
    }
    const bw = asNumber(entry.bounds.w, `parts[${idx}].bounds.w`);
    const bh = asNumber(entry.bounds.h, `parts[${idx}].bounds.h`);
    if (bw <= 0 || bh <= 0) {
      throw new Error(
        `Invalid bounds size ${bw}x${bh} on part "${id}": width and height must be positive`
      );
    }
    const bounds = {
      x: asNumber(entry.bounds.x, `parts[${idx}].bounds.x`),
      y: asNumber(entry.bounds.y, `parts[${idx}].bounds.y`),
      w: bw,
      h: bh,
    };

    let pivotPx: [number, number];
    if (schema === 2 || rawPivot[0] > 1.5 || rawPivot[1] > 1.5) {
      pivotPx = [rawPivot[0], rawPivot[1]];
    } else if (legacyLocalPivots) {
      pivotPx = [bounds.x + rawPivot[0] * bounds.w, bounds.y + rawPivot[1] * bounds.h];
    } else {
      pivotPx = [rawPivot[0] * canvasWidth, rawPivot[1] * canvasHeight];
    }

    let declaredRole: RigRole | undefined;
    if (entry.role !== undefined) {
      const normalized = normalizeDeclaredRole(entry.role);
      if (!normalized) {
        throw new Error(
          `Invalid "parts[${idx}].role" (${id}): unknown role ${JSON.stringify(entry.role)}; expected one of ${ROLE_NAMES.join(', ')}`
        );
      }
      declaredRole = normalized;
    }
    let roleAs: 'face_base' | undefined;
    if (entry.roleAs !== undefined) {
      if (entry.roleAs !== 'face_base')
        throw new Error(`Invalid roleAs on part "${id}": expected "face_base"`);
      roleAs = 'face_base';
    }
    const resolvedRole = resolveRole({
      id,
      group: groupRaw,
      role: declaredRole,
      roleAs,
    }).role;

    const meta: Live2DPartMeta = {
      id,
      name,
      nameZh,
      group: groupRaw,
      zIndex,
      ...(zAnchor !== undefined ? { zAnchor } : {}),
      pivot: pivotPx,
      meshCols,
      meshRows,
      src,
      bounds,
      visible: entry.visible !== false,
      opacity: authoredOpacity(resolvedRole, entry.opacity),
    };
    if (typeof entry.clipBy === 'string' && entry.clipBy.length > 0) {
      meta.clipBy = entry.clipBy;
    }
    for (const key of ['clipInvert', 'maskOnly', 'ledGlow'] as const) {
      const value = entry[key];
      if (value === undefined) continue;
      if (typeof value !== 'boolean')
        throw new Error('Invalid ' + key + ' on part "' + id + '": expected true or false');
      if (key === 'clipInvert' && value && !meta.clipBy)
        throw new Error(
          'Invalid clipInvert on part "' + id + '": it needs clipBy (the part that masks it)'
        );
      if (value || key === 'ledGlow') meta[key] = value;
    }
    if (entry.blend !== undefined) {
      if (entry.blend !== 'multiply')
        throw new Error(`Invalid blend on part "${id}": expected "multiply"`);
      meta.blend = 'multiply';
    }
    if (entry.rideHead !== undefined) {
      if (typeof entry.rideHead !== 'boolean')
        throw new Error(`Invalid rideHead on part "${id}": expected true or false`);
      if (entry.rideHead) meta.rideHead = true;
    }
    if (roleAs !== undefined) {
      meta.roleAs = roleAs;
    }
    if (entry.grip !== undefined) {
      const grip = entry.grip;
      if (!isRecord(grip) || !Array.isArray(grip.at) || grip.at.length !== 2) {
        throw new Error(`Invalid grip on part "${id}"`);
      }
      for (const key of Object.keys(grip)) {
        if (!VALID_GRIP_KEYS.has(key)) {
          throw new Error(`Invalid grip on part "${id}": unknown key "${key}"`);
        }
      }
      const part = asString(grip.part, `parts[${idx}].grip.part`);
      const at = asPair(grip.at, `parts[${idx}].grip.at`);
      let mode: PartGripMode | undefined;
      if (grip.mode !== undefined) {
        if (typeof grip.mode !== 'string' || !VALID_GRIP_MODES.has(grip.mode as PartGripMode)) {
          throw new Error(`Invalid grip.mode "${String(grip.mode)}" on part "${id}"`);
        }
        mode = grip.mode as PartGripMode;
      }
      let at2: [number, number] | undefined;
      if (grip.at2 !== undefined) {
        if (!Array.isArray(grip.at2) || grip.at2.length !== 2) {
          throw new Error(`Invalid grip on part "${id}": at2 must be a [x, y] pair`);
        }
        at2 = asPair(grip.at2, `parts[${idx}].grip.at2`);
        if (Math.hypot(at2[0] - at[0], at2[1] - at[1]) < 1) {
          throw new Error(`Invalid grip on part "${id}": at2 must be at least 1px from at`);
        }
        if (mode !== undefined && mode !== 'rigid') {
          throw new Error(
            `Invalid grip on part "${id}": 2-point grip requires mode "rigid" or omitted`
          );
        }
      }
      let part2: string | undefined;
      if (grip.part2 !== undefined) {
        if (at2 === undefined) {
          throw new Error(`Invalid grip on part "${id}": part2 requires at2`);
        }
        part2 = asString(grip.part2, `parts[${idx}].grip.part2`);
      }
      const parsedGrip: PartGrip = {
        part,
        at,
        ...(mode !== undefined ? { mode } : {}),
        ...(at2 !== undefined ? { at2 } : {}),
        ...(part2 !== undefined ? { part2 } : {}),
      };
      const isPendant = resolvedRole === Role.PENDANT;
      const effectiveMode = resolveEffectiveGripMode(parsedGrip, isPendant);
      if (
        part === id ||
        part2 === id ||
        (effectiveMode === 'blend' && Math.hypot(at[0] - pivotPx[0], at[1] - pivotPx[1]) < 1e-3)
      ) {
        throw new Error(
          `Invalid grip on part "${id}": target and anchor must be distinct from the part and pivot`
        );
      }
      meta.grip = parsedGrip;
    }
    if (entry.angleOpacity !== undefined)
      meta.angleOpacity = readAngleFade(entry.angleOpacity, `parts[${idx}].angleOpacity`);
    if (declaredRole !== undefined) {
      meta.role = declaredRole;
    }
    if (entry.side !== undefined) {
      if (entry.side !== 'L' && entry.side !== 'R' && entry.side !== 'C') {
        throw new Error(
          `Invalid "parts[${idx}].side" (${id}): expected "L", "R" or "C", got ${JSON.stringify(entry.side)}`
        );
      }
      meta.side = entry.side;
    }
    if (entry.mesh !== undefined)
      meta.mesh = parsePartMesh(entry.mesh, `parts[${idx}].mesh (${id})`, bounds);
    if (entry.drape !== undefined) {
      const d = entry.drape;
      const where = `parts[${idx}].drape (${id})`;
      if (!isRecord(d) || !Array.isArray(d.weights))
        throw new Error(`Invalid ${where}: expected { cols, rows, weights }`);
      const cols = Math.round(asNumber(d.cols, `${where}.cols`));
      const rows = Math.round(asNumber(d.rows, `${where}.rows`));
      if (!(cols >= 1 && rows >= 1) || d.weights.length !== (cols + 1) * (rows + 1)) {
        throw new Error(
          `Invalid ${where}: expected ${(cols + 1) * (rows + 1)} weights for a ${cols}x${rows} grid`
        );
      }
      const weights = d.weights.map((w, k) => {
        const n = asNumber(w, `${where}.weights[${k}]`);
        if (!(n >= 0 && n <= 1))
          throw new Error(`Invalid ${where}.weights[${k}]: must be from 0 to 1`);
        return n;
      });
      meta.drape = { cols, rows, weights };
      if (d.amp !== undefined) meta.drape.amp = asNumber(d.amp, `${where}.amp`);
    }
    if (entry.followBody !== undefined) {
      const f = asNumber(entry.followBody, `parts[${idx}].followBody (${id})`);
      if (!(f >= 0 && f <= 1))
        throw new Error(`Invalid "parts[${idx}].followBody" (${id}): expected 0..1, got ${f}`);
      if (f > 0) meta.followBody = f;
    }
    if (entry.hairMode !== undefined) {
      const hm = entry.hairMode;
      if (hm !== 'hang' && hm !== 'tuft') {
        throw new Error(
          `Invalid "parts[${idx}].hairMode" (${id}): expected "hang" or "tuft", got ${JSON.stringify(hm)}`
        );
      }
      if (resolvedRole !== Role.HAIR_BANGS && resolvedRole !== Role.HAIR_SIDE) {
        throw new Error(
          `Invalid "parts[${idx}].hairMode" (${id}): only supported on hair_bangs or hair_side roles (got "${resolvedRole}")`
        );
      }
      meta.hairMode = hm;
    }
    if (entry.swing !== undefined) {
      const sw = entry.swing;
      const where = `parts[${idx}].swing (${id})`;
      if (!isRecord(sw)) throw new Error(`Invalid "${where}": expected { amp, follow?, bend? }`);
      const amp = asNumber(sw.amp, `${where}.amp`);
      if (!(amp >= 0 && amp <= 1.5))
        throw new Error(`Invalid "${where}.amp": expected 0..1.5 radians, got ${amp}`);
      const out: { amp: number; follow?: number; bend?: number } = { amp };
      for (const k of ['follow', 'bend'] as const) {
        if (sw[k] === undefined) continue;
        const v = asNumber(sw[k], `${where}.${k}`);
        if (!(v >= 0 && v <= 1))
          throw new Error(`Invalid "${where}.${k}": expected 0..1, got ${v}`);
        out[k] = v;
      }
      meta.swing = out;
    }
    if (entry.strandGroup !== undefined) {
      const group = entry.strandGroup;
      if (typeof group !== 'boolean' && !(typeof group === 'number' && Number.isFinite(group)))
        throw new Error(
          `Invalid "parts[${idx}].strandGroup" (${id}): expected true, false or a canvas x`
        );
      if (group !== false) meta.strandGroup = group;
    }
    if (entry.strand !== undefined) {
      const st = entry.strand;
      const where = `parts[${idx}].strand (${id})`;
      if (!isRecord(st) || !Array.isArray(st.path) || st.path.length < 2)
        throw new Error(
          `Invalid "${where}": expected { path: [[x, y], ...], outer, amp, parent? }`
        );
      const path = st.path.map((q, k) => asPair(q, `${where}.path[${k}]`));
      const outer = asNumber(st.outer, `${where}.outer`),
        amp = asNumber(st.amp, `${where}.amp`);
      if (!(outer >= 0 && outer <= 1) || !(amp >= 0 && amp <= 1))
        throw new Error(`Invalid "${where}": outer and amp must be from 0 to 1`);
      if (st.parent !== undefined && typeof st.parent !== 'string')
        throw new Error(`Invalid "${where}.parent": expected a part id`);
      meta.strand = { path, outer, amp, ...(st.parent ? { parent: st.parent as string } : {}) };
    }
    if (entry.globeLayer !== undefined) {
      const g = entry.globeLayer;
      if (g !== 'base' && g !== 'fill' && g !== 'line' && g !== 'behind')
        throw new Error(
          `Invalid "parts[${idx}].globeLayer" (${id}): expected base, fill, line or behind`
        );
      meta.globeLayer = g;
    }
    if (entry.headAnchor !== undefined) {
      const a = entry.headAnchor;
      const where = `parts[${idx}].headAnchor (${id})`;
      if (!isRecord(a)) throw new Error(`Invalid "${where}": expected { at: [x, y], kind }`);
      const at = asPair(a.at, `${where}.at`);
      const kind = a.kind === undefined ? 'headwear' : a.kind;
      if (kind !== 'bangs' && kind !== 'side' && kind !== 'back' && kind !== 'headwear') {
        throw new Error(`Invalid "${where}.kind": expected bangs, side, back or headwear`);
      }
      meta.headAnchor = { at, kind };
    }
    return meta;
  });

  // Grip targets may come after the source part or form multi-hop chains, so validate the DAG after all parts are read.
  const gripOrderedParts = resolveGripOrder(parts);
  const seenPartIds = new Set<string>();
  for (let idx = 0; idx < parts.length; idx++) {
    const id = parts[idx].id;
    if (seenPartIds.has(id)) {
      throw new Error(`Duplicate part id "${id}" at parts[${idx}]`);
    }
    seenPartIds.add(id);
  }
  if (gripOrderedParts.length > 0) {
    const partById = new Map<string, Live2DPartMeta>();
    for (const part of parts) {
      if (!partById.has(part.id)) partById.set(part.id, part);
    }
    const validateGripPoint = (
      source: Live2DPartMeta,
      target: Live2DPartMeta,
      point: readonly [number, number]
    ): void => {
      const [gx, gy] = point;
      if (gx < 0 || gy < 0 || gx > canvasWidth || gy > canvasHeight) {
        throw new Error(`Invalid grip on "${source.id}": point outside canvas`);
      }
      for (const part of [source, target]) {
        const { x, y, w, h } = part.bounds;
        if (gx < x || gy < y || gx > x + w || gy > y + h) {
          throw new Error(`Invalid grip on "${source.id}": point outside "${part.id}" bounds`);
        }
      }
    };
    for (const source of gripOrderedParts) {
      const grip = source.grip!;
      const target = partById.get(grip.part)!;
      validateGripPoint(source, target, grip.at);
      if (grip.at2) {
        const target2 = grip.part2 ? partById.get(grip.part2)! : target;
        validateGripPoint(source, target2, grip.at2);
      }
    }
  }

  // Strand parents may be listed in any order; this refuses unknown ones and loops.
  buildStrands(new Map(parts.flatMap((q) => (q.strand ? [[q.id, q.strand] as const] : []))));

  resolvePartZAnchors(parts);
  for (const part of parts) {
    if (!Number.isFinite(part.zIndex)) {
      throw new Error(
        `Unresolved zAnchor on part "${part.id}": no matching target and no fallback zIndex`
      );
    }
  }
  parts.sort((a, b) => a.zIndex - b.zIndex);

  const bust = resolveRigBust(
    raw.bust,
    schema,
    canvasWidth,
    canvasHeight,
    neckPivot,
    eyeLCenter,
    eyeRCenter,
    parts
  );

  const mirrorAxisX =
    raw.mirrorAxisX === undefined ? canvasWidth / 2 : asNumber(raw.mirrorAxisX, 'mirrorAxisX');
  const topDeformers =
    raw.deformers === undefined
      ? null
      : parseDeformerList(
          raw.deformers,
          'deformers',
          new Map(parts.map((p) => [p.id, p])),
          Math.max(canvasWidth, canvasHeight) * 2,
          'keyforms',
          mirrorAxisX
        );
  const headTurn = readHeadTurn(raw.head9Axis, parts, canvasWidth, canvasHeight, topDeformers);
  const sectionIssues: RigIssue[] = [];
  let physics: PhysicsChainSpec[] | null = null;
  const physicsFps =
    isRecord(raw.physics) &&
    typeof raw.physics.fps === 'number' &&
    raw.physics.fps >= 30 &&
    raw.physics.fps <= 120
      ? raw.physics.fps
      : null;
  let expressions: ExpressionPreset[] | null = null;
  let visemes: VowelPreset[] | null = null;
  collect(sectionIssues, 'physics', () => (physics = parsePhysics(raw.physics)));
  collect(sectionIssues, 'expressions', () => (expressions = parseExpressions(raw.expressions)));
  collect(sectionIssues, 'visemes', () => (visemes = parseVisemes(raw.visemes)));
  let blends: RigBlend[] = [];
  collect(sectionIssues, 'blends', () => {
    blends = parseBlends(
      raw.blends,
      headTurn?.deformers ?? [],
      parts,
      Math.max(canvasWidth, canvasHeight) * 2,
      mirrorAxisX
    );
  });
  let glue: RigGlue[] = [];
  collect(sectionIssues, 'glue', () => {
    glue = parseGlue(raw.glue, parts, mirrorAxisX);
  });
  let armSwing: ArmSwingConfig | null = null;
  collect(sectionIssues, 'armSwing', () => (armSwing = parseArmSwing(raw.armSwing)));
  if (sectionIssues.length > 0) throw new RigValidationError(sectionIssues);

  const hashPayload = [
    packId,
    modelName,
    version,
    `${canvasWidth}x${canvasHeight}`,
    headPivot.join(','),
    ...(faceTurn ? [JSON.stringify(faceTurn)] : []),
    ...(headRange ? [JSON.stringify(headRange)] : []),
    ...(hairHang !== undefined ? [`hh:${hairHang}`] : []),
    ...(jawMesh ? [JSON.stringify(jawMesh), String(mouthCenter[0])] : []),
    ...(mouth ? [`:mp(${fingerprintMouthProfile(mouth)})`] : []),
    neckPivot.join(','),
    bust
      ? `${bust.left.join(',')}|${bust.right.join(',')}|${bust.radius.join(',')}|${bust.amount}`
      : 'nobust',
    headTurnFingerprint(headTurn),
    ...(physics ? [JSON.stringify(physics)] : []),
    ...(physicsFps ? [`fps${physicsFps}`] : []),
    ...(blends.length ? [JSON.stringify(blends)] : []),
    ...(glue.length ? [`glue:${JSON.stringify(glue)}`] : []),
    ...(armSwing ? [`armSwing:${JSON.stringify(armSwing)}`] : []),
    ...(expressions ? [JSON.stringify(expressions)] : []),
    ...(visemes ? [JSON.stringify(visemes)] : []),
    parts.map(partFingerprint).join('|'),
  ].join('#');

  const rigHash = fnv1aHash(hashPayload);
  const ownRoots =
    options?.assetBaseUrl && options.cacheTagByRigHash
      ? [options.assetBaseUrl, options.rebindSameRepoFloatingUrls?.targetRepoBaseUrl]
      : [];
  tagOwnPartUrls(parts, rigHash, ownRoots);

  return {
    schema: 2,
    packId,
    contentHash: rigHash,
    modelName,
    version,
    canvasWidth,
    canvasHeight,
    headPivot,
    faceTurn,
    ...(headRange ? { headRange } : {}),
    ...(hairHang !== undefined ? { hairHang } : {}),
    ...(jawMesh ? { jawMesh } : {}),
    ...(mouth ? { mouth } : {}),
    neckPivot,
    eyeLCenter,
    eyeRCenter,
    mouthCenter,
    parts,
    bust,
    head9Axis: headTurn,
    physics,
    physicsFps,
    expressions,
    visemes,
    blends,
    glue,
    armSwing,
    capabilities: deriveRigCapabilities(parts, bust, headTurn, expressions, blends),
  };
}
