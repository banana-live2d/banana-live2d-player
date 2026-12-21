import { createDefaultParams, PARAM_DEFINITIONS } from '../types/live2d.ts';
import type { ParamId, ParamValues } from '../types/live2d.ts';

/**
 * Motions that belong to a character (motions.json next to its rig.json). Idle ones play by
 * themselves, one after the other, on top of whatever moves the character. Click ones play once
 * when they are asked for, and take over the parameters they have keys for. Hold ones are poses
 * that are switched on and off: they run to their last keyframe and stay there, and run back
 * when switched off. They should only have keys for what the pose needs; the rest keeps moving.
 */
export interface ModelMotion {
  id: string;
  name: string;
  /** The name in other languages, by locale ("en", "zh-TW"); `name` where one is missing. */
  names?: Readonly<Record<string, string>>;
  kind: 'idle' | 'click' | 'hold';
  /** Hold ones of one group never show together: the old one goes before the new one comes. */
  group?: string;
  durationSec: number;
  /** Evenly spaced, the first at 0 and the last at the end. */
  keyframes: readonly { params: Readonly<Record<string, number>> }[];
}

const FADE_IN = 0.15;
const FADE_OUT = 0.3;
const REST = createDefaultParams();
const RANGES = new Map(PARAM_DEFINITIONS.map((d) => [d.id as string, d]));
const EYES = new Set(['ParamEyeLOpen', 'ParamEyeROpen']);
const near = (now: number, goal: number, step: number) =>
  now < goal ? Math.min(goal, now + step) : Math.max(goal, now - step);

/** Reads the file, leaving out what cannot be played. */
export function parseModelMotions(data: unknown): ModelMotion[] {
  const list = (data as { motions?: unknown } | null)?.motions;
  if (!Array.isArray(list)) return [];
  const seen = new Set<string>();
  return list.flatMap((m): ModelMotion[] => {
    const { id, durationSec, keyframes } = m ?? {};
    if (typeof id !== 'string' || !id.trim() || seen.has(id)) return [];
    if (
      !Number.isFinite(durationSec) ||
      durationSec <= 0 ||
      !Array.isArray(keyframes) ||
      keyframes.length < 2
    )
      return [];
    // A malformed channel can otherwise feed NaN to every following physics frame.
    for (const key of keyframes) {
      const params = key?.params;
      if (
        !params ||
        typeof params !== 'object' ||
        Array.isArray(params) ||
        !Object.values(params).every(Number.isFinite)
      )
        return [];
    }
    seen.add(id);
    const label = m.name ?? m.summary;
    const name = typeof label === 'string' && label.trim() ? label : id;
    // Files from before there were two kinds only say whether the motion loops.
    const kind = m.kind ?? (m.loop ? 'idle' : 'click');
    const names = Object.fromEntries(
      Object.entries(m.names && typeof m.names === 'object' ? m.names : {}).filter(
        (e): e is [string, string] => typeof e[1] === 'string' && e[1].trim() !== ''
      )
    );
    const known = kind === 'idle' || kind === 'hold' ? kind : 'click';
    const group = known === 'hold' && typeof m.group === 'string' && m.group ? m.group : undefined;
    return [
      {
        id,
        name,
        ...(Object.keys(names).length && { names }),
        kind: known,
        ...(group && { group }),
        durationSec,
        keyframes,
      },
    ];
  });
}

function valuesAt({ keyframes, durationSec }: ModelMotion, sec: number): Record<string, number> {
  const at = Math.max(0, Math.min(1, sec / durationSec)) * (keyframes.length - 1);
  const i = Math.min(keyframes.length - 2, Math.floor(at));
  const [a, b] = [keyframes[i].params, keyframes[i + 1].params];
  return Object.fromEntries(
    Object.entries(a).map(([p, v]) => [p, v + ((b[p] ?? v) - v) * (at - i)])
  );
}

interface Playing {
  motion: ModelMotion;
  sec: number;
  weight: number;
  /** Gives way to another one, or was stopped. */
  ending: boolean;
}

export class ModelMotionPlayer {
  private idle: ModelMotion[] = [];
  private idles: Playing[] = [];
  private idleWeight = 0;
  private clicks: Playing[] = [];
  private holds: { motion: ModelMotion; sec: number; on: boolean }[] = [];
  private readonly onChange: (id: string | null) => void;

  /** `onChange` hears which click motion plays now. */
  constructor(onChange: (id: string | null) => void = () => undefined) {
    this.onChange = onChange;
  }

  setIdle(motions: readonly ModelMotion[]): void {
    this.idle = motions.filter((m) => m.kind === 'idle');
    for (const p of this.idles) p.ending = true;
  }
  play(motion: ModelMotion): void {
    for (const p of this.clicks) p.ending = true;
    this.clicks.push({ motion, sec: 0, weight: 0, ending: false });
    this.onChange(motion.id);
  }
  stop(): void {
    if (this.clicks.some((p) => !p.ending)) this.onChange(null);
    for (const p of this.clicks) p.ending = true;
  }

  /** The hold motions that are on from now; the others go back. Of one group the last one counts. */
  setHeld(motions: readonly ModelMotion[]): void {
    const on = motions.filter(
      (m, i) =>
        m.kind === 'hold' && !(m.group && motions.slice(i + 1).some((n) => n.group === m.group))
    );
    for (const h of this.holds) {
      const now = on.find((m) => m.id === h.motion.id);
      h.on = now !== undefined;
      // The file may have been read again: the pose as it is now.
      if (now) h.motion = now;
    }
    for (const motion of on)
      if (!this.holds.some((h) => h.motion.id === motion.id))
        this.holds.push({ motion, sec: 0, on: true });
  }

  /** Changes `working` in place. True when the motions blink by themselves. */
  sample(working: ParamValues, dt: number, idleOn: boolean): boolean {
    const safeDt = !Number.isFinite(dt) || dt <= 0 ? 0 : dt;
    const eyes = this.sampleIdle(working, safeDt, idleOn);
    this.sampleHolds(working, safeDt);
    return this.sampleClicks(working, safeDt) || eyes;
  }

  private sampleIdle(working: ParamValues, dt: number, on: boolean): boolean {
    this.idleWeight = near(this.idleWeight, on ? 1 : 0, dt / FADE_OUT);
    const now = this.idles.find((p) => !p.ending);
    // The next one starts while this one fades, so its end need not match any beginning.
    if (now && now.sec >= now.motion.durationSec && !this.repeats(now.motion)) now.ending = true;
    if (this.idle.length && (!now || now.ending)) {
      const next = now ? this.idle.findIndex((m) => m.id === now.motion.id) + 1 : 0;
      const motion = this.idle[next % this.idle.length];
      this.idles.push({ motion, sec: 0, weight: this.idles.length ? 0 : 1, ending: false });
    }
    let eyes = false;
    for (const p of this.idles) {
      p.sec += dt;
      if (this.repeats(p.motion) && !p.ending) p.sec %= p.motion.durationSec;
      p.weight = near(p.weight, p.ending ? 0 : 1, dt / FADE_OUT);
      const w = p.weight * this.idleWeight;
      for (const [param, v] of Object.entries(valuesAt(p.motion, p.sec))) {
        const id = param as ParamId;
        if (!RANGES.has(id)) continue;
        const rest = REST[id];
        if (EYES.has(param)) {
          working[id] *= 1 + (v / rest - 1) * w;
          eyes ||= w > 0;
        } else working[id] = within(param, working[id] + (v - rest) * w);
      }
    }
    this.idles = this.idles.filter((p) => !p.ending || p.weight > 0);
    return eyes;
  }
  /** Alone, and ending as it began: it can go round without a fade. */
  private repeats(motion: ModelMotion): boolean {
    if (this.idle.length !== 1 || this.idle[0] !== motion) return false;
    const [a, b] = [motion.keyframes[0].params, motion.keyframes.at(-1)!.params];
    return Object.keys(a).every((p) => Math.abs(a[p] - b[p]) < 1e-3);
  }

  /** Blinking goes on under a hold: it only multiplies how far the eyes are open. */
  private sampleHolds(working: ParamValues, dt: number): void {
    for (const h of this.holds) {
      const { group, durationSec } = h.motion;
      const waits =
        h.on && group && this.holds.some((o) => !o.on && o.sec > 0 && o.motion.group === group);
      if (!waits) h.sec = near(h.sec, h.on ? durationSec : 0, dt);
      const t = Math.min(1, h.sec / Math.min(FADE_IN, durationSec));
      const w = t * t * (3 - 2 * t);
      if (!w) continue;
      for (const [param, v] of Object.entries(valuesAt(h.motion, h.sec))) {
        const id = param as ParamId;
        if (RANGES.has(id)) working[id] += (v - working[id]) * w;
      }
    }
    this.holds = this.holds.filter((h) => h.on || h.sec > 0);
  }

  private sampleClicks(working: ParamValues, dt: number): boolean {
    let eyes = false;
    for (const p of this.clicks) {
      p.sec += dt;
      if (p.sec >= p.motion.durationSec && !p.ending) {
        p.ending = true;
        this.onChange(null);
      }
      p.weight = near(p.weight, p.ending ? 0 : 1, dt / (p.ending ? FADE_OUT : FADE_IN));
      const w = p.weight * p.weight * (3 - 2 * p.weight);
      for (const [param, v] of Object.entries(valuesAt(p.motion, p.sec))) {
        const id = param as ParamId;
        if (!RANGES.has(id)) continue;
        working[id] += (v - working[id]) * w;
        eyes ||= EYES.has(param) && w > 0;
      }
    }
    this.clicks = this.clicks.filter((p) => !p.ending || p.weight > 0);
    return eyes;
  }
}

function within(param: string, v: number): number {
  const range = RANGES.get(param);
  return range ? Math.max(range.min, Math.min(range.max, v)) : v;
}
