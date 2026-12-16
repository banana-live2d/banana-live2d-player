/**
 * A part that shows only while the head is turned some way: the shading on the far cheek, a
 * layer meant for the profile. rig.json gives it per part as `angleOpacity`, for the turn
 * (x, ParamAngleX) and the nod (y, ParamAngleY) separately; both in degrees.
 *
 * On one axis the part is at maxOpacity between the end of its fade-in and the start of its
 * fade-out, at minOpacity before the fade-in starts and after the fade-out ends, and eases
 * between the two across each fade. A side with no fade stays at maxOpacity.
 */

interface AngleFadeAxis {
  readonly minOpacity: number;
  readonly maxOpacity: number;
  readonly fadeInStart?: number;
  readonly fadeInEnd?: number;
  readonly fadeOutStart?: number;
  readonly fadeOutEnd?: number;
}

export interface PartAngleFade {
  readonly x?: AngleFadeAxis;
  readonly y?: AngleFadeAxis;
}

const unit = (v: number): number => (v > 0 ? (v < 1 ? v : 1) : 0);

/** 0 up to `from`, 1 from `to` on, eased in between. */
function easedStep(from: number, to: number, angle: number): number {
  const t = unit((angle - from) / (to - from));
  return t * t * (3 - 2 * t);
}

function alongAxis(axis: AngleFadeAxis, angle: number): number {
  let shown = 1;
  if (axis.fadeInStart !== undefined && axis.fadeInEnd !== undefined) {
    shown *= easedStep(axis.fadeInStart, axis.fadeInEnd, angle);
  }
  if (axis.fadeOutStart !== undefined && axis.fadeOutEnd !== undefined) {
    shown *= 1 - easedStep(axis.fadeOutStart, axis.fadeOutEnd, angle);
  }
  return unit(axis.minOpacity + (axis.maxOpacity - axis.minOpacity) * shown);
}

/**
 * What to multiply the part's opacity by at these head angles (degrees), 0 to 1. An angle that
 * is not a number counts as 0, the head facing forward.
 */
export function angleFade(fade: PartAngleFade, angleX: number, angleY: number): number {
  let alpha = 1;
  if (fade.x) alpha *= alongAxis(fade.x, Number.isFinite(angleX) ? angleX : 0);
  if (fade.y) alpha *= alongAxis(fade.y, Number.isFinite(angleY) ? angleY : 0);
  return unit(alpha);
}

const AXIS_FIELDS: readonly (keyof AngleFadeAxis)[] = [
  'minOpacity',
  'maxOpacity',
  'fadeInStart',
  'fadeInEnd',
  'fadeOutStart',
  'fadeOutEnd',
];

function readAxis(raw: unknown, where: string): AngleFadeAxis {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(
      `${where}: expected an object such as { "maxOpacity": 1, "fadeInStart": 10, "fadeInEnd": 25 }`
    );
  }
  const given = raw as Record<string, unknown>;
  const read: Partial<Record<keyof AngleFadeAxis, number>> = {};
  for (const [name, value] of Object.entries(given)) {
    if (!(AXIS_FIELDS as readonly string[]).includes(name)) {
      throw new Error(
        `${where}.${name}: not a field of an angle fade (the fields are ${AXIS_FIELDS.join(', ')})`
      );
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`${where}.${name}: expected a number, got ${JSON.stringify(value)}`);
    }
    read[name as keyof AngleFadeAxis] = value;
  }
  const min = read.minOpacity ?? 0;
  const max = read.maxOpacity ?? 1;
  if (min < 0 || max > 1 || min > max) {
    throw new Error(
      `${where}: minOpacity (${min}) and maxOpacity (${max}) must lie in 0..1 with minOpacity no larger`
    );
  }
  const fades = [
    ['fadeInStart', 'fadeInEnd'],
    ['fadeOutStart', 'fadeOutEnd'],
  ] as const;
  for (const [start, end] of fades) {
    const from = read[start];
    const to = read[end];
    if ((from === undefined) !== (to === undefined)) {
      throw new Error(
        `${where}: ${start} and ${end} come as a pair; only ${from === undefined ? end : start} is given`
      );
    }
    if (from !== undefined && to !== undefined && from >= to) {
      throw new Error(`${where}: ${start} (${from}) must be smaller than ${end} (${to})`);
    }
  }
  if (read.fadeInStart === undefined && read.fadeOutStart === undefined) {
    throw new Error(
      `${where}: give a fade-in (fadeInStart, fadeInEnd), a fade-out (fadeOutStart, fadeOutEnd) or both`
    );
  }
  if (
    read.fadeInEnd !== undefined &&
    read.fadeOutStart !== undefined &&
    read.fadeInEnd > read.fadeOutStart
  ) {
    throw new Error(
      `${where}: the fade-in ends at ${read.fadeInEnd}, after the fade-out starts at ${read.fadeOutStart}`
    );
  }
  return { ...read, minOpacity: min, maxOpacity: max };
}

/** Reads a part's `angleOpacity` from rig.json, or throws saying which field is wrong and why. */
export function readAngleFade(raw: unknown, where: string): PartAngleFade {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(`${where}: expected an object with "x", "y" or both`);
  }
  const given = raw as Record<string, unknown>;
  for (const name of Object.keys(given)) {
    if (name !== 'x' && name !== 'y')
      throw new Error(`${where}.${name}: an angle fade has only "x" (the turn) and "y" (the nod)`);
  }
  if (given.x === undefined && given.y === undefined) {
    throw new Error(`${where}: give "x" (the turn), "y" (the nod) or both`);
  }
  return {
    ...(given.x !== undefined ? { x: readAxis(given.x, `${where}.x`) } : {}),
    ...(given.y !== undefined ? { y: readAxis(given.y, `${where}.y`) } : {}),
  };
}
