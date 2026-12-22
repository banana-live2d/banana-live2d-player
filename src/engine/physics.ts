import { extendSoft, MultiPendulumChain } from './bezierWarp.ts';
import {
  createDefaultParams,
  type ParamValues,
  type PhysicsConfig,
  type PhysicsExternalForce,
} from '../types/live2d.ts';
import {
  DEFAULT_PHYSICS_CHAINS,
  physicsParamCenter,
  physicsParamRange,
  type PhysicsChainSpec,
  type PhysicsSignal,
} from './physicsChains.ts';
import type { HairPhysicsTuning, RigHeadRangeConfig } from '../characters/types.ts';

/**
 * Secondary-Motion Physics Engine
 *
 * Our own coupled multi-stage pendulum chains:
 * - 2-step Bangs chain
 * - 3-step Side Hair chain (mid + trailing sky-cyan tips)
 * - 3-step Back Hair chain (mid + trailing fluffy tips)
 * - 2-step High-Bounce Ahoge chain
 * - 2-step Cybernetic Cat-Ear metallic spring
 * - 2D Liquid "Eye Jelly" X/Y wobble oscillator (for glossy iris highlights)
 * - High-frequency Outer Eyelash Wing micro-wiggle
 * - 2-step Heavy Pleated Skirt cloth pendulum
 * - 3-step Light Dangling Ribbon & Hip Pouch pendulum
 * - 3-step Aquatic Whale Tail coupled S-wave pendulum
 * - Smooth Shoulder/Sleeve Arm follow-through
 * - 2D under-damped Bust spring (drives the renderer's local chest mesh-deform field)
 */
/** A frame longer than this many physics steps drops the rest (no spiral after a stall). */
const MAX_STEPS_PER_FRAME = 8;

/** The fastest body shift the bust reacts to, in parameter units a second. */
const MAX_SHIFT_SPEED = 8;
const BODY_SHIFT_PARAMS = ['ParamBodyPosX', 'ParamBodyPosY', 'ParamBodyPosZ'] as const;

/** How far the body is shifted along one axis (0 x, 1 y, 2 z). A value that is not a number counts as none. */
function bodyShift(params: ParamValues, axis: number): number {
  const shift = params[BODY_SHIFT_PARAMS[axis]];
  return Number.isFinite(shift) ? shift : 0;
}

/** Parameters the physics writes: every chain output plus the bust spring. */
function outputIdsOf(specs: readonly PhysicsChainSpec[]): string[] {
  return [
    ...new Set([
      ...specs.flatMap((c) => c.outputs.map((o) => o.param)),
      'ParamBustX',
      'ParamBustY',
    ]),
  ];
}

const BASE_INPUT_PARAMS = [
  'ParamAngleX',
  'ParamAngleY',
  'ParamBodyAngleX',
  'ParamBodyAngleZ',
  'ParamBodyAngleY',
  'ParamBreath',
  ...BODY_SHIFT_PARAMS,
] as const;

interface PhysicsEngineCache {
  inputKeys: string[];
  lastInput: Float64Array;
  lastIsNum: Uint8Array;
  hasLastInput: boolean;
  outputClamps: Map<string, number | undefined>;
  signalsScratch: Record<PhysicsSignal, number>;
}

const physicsCaches = new WeakMap<Live2DPhysicsEngine, PhysicsEngineCache>();

function populatePhysicsCache(cache: PhysicsEngineCache, specs: readonly PhysicsChainSpec[]): void {
  const keySet = new Set<string>(BASE_INPUT_PARAMS);
  const clamps = new Map<string, number | undefined>();
  for (const spec of specs) {
    for (const t of spec.angle) if (t.param) keySet.add(t.param);
    for (const t of spec.move) if (t.param) keySet.add(t.param);
    for (const o of spec.outputs) {
      if (!clamps.has(o.param)) clamps.set(o.param, o.clamp);
    }
  }
  const inputKeys = [...keySet];
  cache.inputKeys = inputKeys;
  cache.lastInput = new Float64Array(inputKeys.length);
  cache.lastIsNum = new Uint8Array(inputKeys.length);
  cache.hasLastInput = false;
  cache.outputClamps = clamps;
}

function getPhysicsCache(
  engine: Live2DPhysicsEngine,
  specs: readonly PhysicsChainSpec[]
): PhysicsEngineCache {
  let cache = physicsCaches.get(engine);
  if (!cache) {
    cache = {
      inputKeys: [],
      lastInput: new Float64Array(0),
      lastIsNum: new Uint8Array(0),
      hasLastInput: false,
      outputClamps: new Map(),
      signalsScratch: {
        breeze1: 0,
        breeze2: 0,
        aquatic: 0,
        gravityX: 0,
        gravityY: 0,
        shakeX: 0,
        shakeY: 0,
      },
    };
    populatePhysicsCache(cache, specs);
    physicsCaches.set(engine, cache);
  }
  return cache;
}

const finiteOr = (v: number, fallback: number): number => (Number.isFinite(v) ? v : fallback);

export class Live2DPhysicsEngine {
  private chainSpecs: readonly PhysicsChainSpec[] = DEFAULT_PHYSICS_CHAINS;
  private chains: MultiPendulumChain[] = DEFAULT_PHYSICS_CHAINS.map(
    (c) => new MultiPendulumChain(c.nodes.map((n) => ({ ...n })))
  );
  /** Previous step's parameter values (for `move` inputs). */
  private prevParams: Record<string, number> = {};
  /** Fixed physics step (s); 1/60 unless the rig sets physics.fps. */
  private stepSec = 1 / 60;
  private accumulator = 0;
  /** Simulation clock: advances by stepSec per step (breeze, water wave). */
  private simTime = 0;
  private stepInput: ParamValues = createDefaultParams();
  // Retained for API snapshot stability; snapshots live in physicsCaches Float64Array.
  // oxlint-disable-next-line no-unused-private-class-members
  private lastStepInput: Record<string, number> | null = null;
  /** Latest physics outputs, shown until the next step. */
  private physicsOut: Record<string, number> = {};
  private physicsPrevOut: Record<string, number> = {};
  private outputIds: string[] = outputIdsOf(DEFAULT_PHYSICS_CHAINS);
  /** Diagnostics: largest move input (after weights, before limit) seen per chain since setChains. */
  public readonly impulsePeak: Record<string, number> = {};

  // Bust 2D spring state (normalized offsets; +Y = sag down in canvas space)
  private bustX = 0;
  private bustVX = 0;
  private bustY = 0;
  private bustVY = 0;
  private prevBodyY = 0;
  private prevBreath = 0.5;

  private prevAngleX = 0;
  private prevAngleY = 0;
  private prevBodyX = 0;
  private prevBodyZ = 0;
  /** Where the body stood (ParamBodyPosX, Y, Z) at the last step, and how fast it was shifting then. */
  private readonly shiftWas = [0, 0, 0];
  private readonly shiftSpeed = [0, 0, 0];
  private prevInitialized = false;

  private elapsed = 0;
  private hairDampingScale = 1;
  private hairImpulseScale = 1;
  private headRangeX = 1;
  private headRangeY = 1;
  private headRangeZ = 1;
  private blinkTimer = 2.4;
  private blinkPhase = -1;
  private stageScratch = new Float32Array(4);
  private outParams: ParamValues = createDefaultParams();

  /**
   * Per-character hair tuning from the pack's `render.hairPhysics`, on top of the user's
   * PhysicsConfig. Pass undefined to go back to the shared defaults.
   */
  public setHairTuning(tuning: HairPhysicsTuning | undefined): void {
    const d = tuning && Number.isFinite(tuning.damping) ? tuning.damping : 1;
    const i = tuning && Number.isFinite(tuning.impulse) ? tuning.impulse : 1;
    this.hairDampingScale = Math.max(0.05, Math.min(4, d));
    this.hairImpulseScale = Math.max(0, Math.min(2, i));
  }

  /**
   * Per-rig head-angle range multiplier from `rig.json` `headRange`, keeping secondary physics
   * proportional to the renderer's effective head motion. Pass undefined to reset to 1.
   */
  public setHeadRange(range: RigHeadRangeConfig | undefined): void {
    const rx = range && Number.isFinite(range.x) ? range.x : 1;
    const ry = range && Number.isFinite(range.y) ? range.y : 1;
    const rz = range && Number.isFinite(range.z) ? range.z : 1;
    this.headRangeX = Math.max(0.1, Math.min(1.5, rx));
    this.headRangeY = Math.max(0.1, Math.min(1.5, ry));
    this.headRangeZ = Math.max(0.1, Math.min(1.5, rz));
  }

  /**
   * Pendulum chains from the rig (`physics.chains`). Pass null/undefined for the built-in
   * defaults. Rebuilds the chains from rest.
   */
  public setChains(
    specs: readonly PhysicsChainSpec[] | null | undefined,
    fps?: number | null
  ): void {
    this.chainSpecs = specs ?? DEFAULT_PHYSICS_CHAINS;
    this.chains = this.chainSpecs.map(
      (c) => new MultiPendulumChain(c.nodes.map((n) => ({ ...n })))
    );
    this.outputIds = outputIdsOf(this.chainSpecs);
    populatePhysicsCache(getPhysicsCache(this, this.chainSpecs), this.chainSpecs);
    for (const k of Object.keys(this.impulsePeak)) delete this.impulsePeak[k];
    this.stepSec = 1 / (fps && Number.isFinite(fps) && fps > 0 ? fps : 60);
    this.prevParams = {};
    this.clearSteps();
  }

  private clearSteps(): void {
    this.accumulator = 0;
    this.lastStepInput = null;
    const cache = physicsCaches.get(this);
    if (cache) cache.hasLastInput = false;
    this.physicsOut = {};
    this.physicsPrevOut = {};
  }

  public reset(): void {
    for (const chain of this.chains) chain.reset();
    this.bustX = 0;
    this.bustVX = 0;
    this.bustY = 0;
    this.bustVY = 0;
    this.prevInitialized = false;
    this.prevParams = {};
    this.clearSteps();
    this.blinkPhase = -1;
    this.blinkTimer = 2.2;
  }

  public update(
    dtRaw: number,
    input: ParamValues,
    config: PhysicsConfig,
    allowAutoBlink: boolean,
    externalForce?: PhysicsExternalForce
  ): ParamValues {
    const dt = Number.isFinite(dtRaw) ? Math.min(Math.max(dtRaw, 0.001), 0.05) : 1 / 60;
    this.elapsed += dt;

    const out = this.outParams;
    Object.assign(out, input);

    // 1. Natural Breathing cycle
    if (config.breathEnabled) {
      const speed = finiteOr(config.breathSpeed, 1);
      const amp = finiteOr(config.breathAmp, 1);
      const wave = 0.5 + 0.5 * Math.sin(this.elapsed * 1.82 * speed);
      out.ParamBreath = Math.min(1, Math.max(0, wave * Math.min(1.4, amp)));
    }

    // 2. Cybernetic Cat-Ear LED subtle alive pulse
    if (config.ledPulse) {
      const pulse = 0.09 * Math.sin(this.elapsed * 2.55) + 0.03 * Math.sin(this.elapsed * 5.2);
      out.ParamCatEarGlow = Math.max(0, Math.min(1.5, finiteOr(out.ParamCatEarGlow, 0) + pulse));
    }

    // 3. Natural Asymmetric Anime Auto-Blink (occasional double-blink!)
    if (config.autoBlink && allowAutoBlink) {
      if (this.blinkPhase < 0) {
        this.blinkTimer -= dt;
        if (this.blinkTimer <= 0) {
          this.blinkPhase = 0;
          const isDoubleBlink = Math.random() < 0.16;
          const jitter = 0.65 + Math.random() * 0.7;
          this.blinkTimer = isDoubleBlink ? 0.28 : Math.max(1.2, config.blinkInterval * jitter);
        }
      } else {
        const blinkDuration = 0.19;
        this.blinkPhase += dt / blinkDuration;
        if (this.blinkPhase >= 1) {
          this.blinkPhase = -1;
        } else {
          const p = this.blinkPhase;
          const closedAmount =
            p < 0.36
              ? Math.sin((p / 0.36) * (Math.PI / 2))
              : Math.cos(((p - 0.36) / 0.64) * (Math.PI / 2));
          const mult = Math.max(0, 1 - closedAmount);
          out.ParamEyeLOpen *= mult;
          out.ParamEyeROpen *= mult;
        }
      }
    }

    // 4. Pendulum chains and bust spring, on a fixed time step (see stepPhysics).
    if (config.enabled) {
      this.accumulator += dt;
      let steps = 0;
      while (this.accumulator >= this.stepSec - 1e-9 && steps < MAX_STEPS_PER_FRAME) {
        this.accumulator -= this.stepSec;
        steps++;
      }
      if (this.accumulator >= this.stepSec) this.accumulator = 0; // a long stall: drop the backlog
      const frame = out as unknown as Record<string, number>;
      const cache = getPhysicsCache(this, this.chainSpecs);
      const keys = cache.inputKeys;
      const lastInput = cache.lastInput;
      const lastIsNum = cache.lastIsNum;
      if (steps > 0) {
        const hasFrom = cache.hasLastInput;
        for (let s = 1; s <= steps; s++) {
          // Each step reads the inputs at its own time: between the last frame and this one.
          const a = Math.min(1, (dt - this.accumulator - (steps - s) * this.stepSec) / dt);
          const stepIn = this.stepInput as unknown as Record<string, number>;
          if (!hasFrom || a === 1) {
            for (let k = 0; k < keys.length; k++) {
              const key = keys[k];
              stepIn[key] = frame[key];
            }
          } else {
            for (let k = 0; k < keys.length; k++) {
              const key = keys[k];
              const v = frame[key];
              stepIn[key] =
                typeof v === 'number' && lastIsNum[k] === 1
                  ? lastInput[k] + (v - lastInput[k]) * a
                  : v;
            }
          }
          this.simTime += this.stepSec;
          this.stepPhysics(this.stepSec, this.stepInput, config, externalForce);
          for (const id of this.outputIds) {
            this.physicsPrevOut[id] = this.physicsOut[id] ?? stepIn[id];
            this.physicsOut[id] = stepIn[id];
          }
        }
      }
      for (let k = 0; k < keys.length; k++) {
        const v = frame[keys[k]];
        if (typeof v === 'number') {
          lastInput[k] = v;
          lastIsNum[k] = 1;
        } else {
          lastInput[k] = NaN;
          lastIsNum[k] = 0;
        }
      }
      cache.hasLastInput = true;
      // This frame is `accumulator` seconds past the last step: extend the last step's motion
      // by that much (exactly the step's state when the frame lands on a step, as at 60 fps).
      const ahead = this.accumulator > 1e-9 ? this.accumulator / this.stepSec : 0;
      for (const id of this.outputIds) {
        const v = this.physicsOut[id];
        if (v === undefined) continue;
        const p = this.physicsPrevOut[id] ?? v;
        // Never past the range the step itself could produce: the bust is a tanh (+-1), the
        // chains ease into their limit.
        if (!ahead) frame[id] = v;
        else if (id === 'ParamBustX' || id === 'ParamBustY')
          frame[id] = Math.max(-1, Math.min(1, v + (v - p) * ahead));
        else {
          const extrapolated = extendSoft(p, v, ahead);
          const lim = cache.outputClamps.get(id);
          frame[id] =
            lim !== undefined ? Math.max(-lim, Math.min(lim, extrapolated)) : extrapolated;
        }
      }
    } else {
      // Drop the spring state too, so re-enabling starts from rest instead of a frozen jolt.
      this.bustX = this.bustVX = this.bustY = this.bustVY = 0;
      out.ParamBustX = 0;
      out.ParamBustY = 0;
      this.accumulator = 0;
      this.clearSteps();
      this.prevInitialized = false;
      this.prevParams = {};
    }

    return out;
  }

  /**
   * One fixed physics step: chains and bust advance by dt with the parameters in `out`, and their
   * outputs are written back into `out`. Velocities are measured between consecutive steps.
   */
  private stepPhysics(
    dt: number,
    out: ParamValues,
    config: PhysicsConfig,
    externalForce?: PhysicsExternalForce
  ): void {
    if (!this.prevInitialized) {
      this.prevAngleX = finiteOr(out.ParamAngleX, 0);
      this.prevAngleY = finiteOr(out.ParamAngleY, 0);
      this.prevBodyX = finiteOr(out.ParamBodyAngleX, 0);
      this.prevBodyZ = finiteOr(out.ParamBodyAngleZ, 0);
      this.prevBodyY = finiteOr(out.ParamBodyAngleY, 0);
      this.rememberShift(out);
      this.prevBreath = finiteOr(out.ParamBreath, 0.5);
      this.prevInitialized = true;
    }
    const angleX = finiteOr(out.ParamAngleX, this.prevAngleX);
    const angleY = finiteOr(out.ParamAngleY, this.prevAngleY);
    const bodyX = finiteOr(out.ParamBodyAngleX, this.prevBodyX);
    const bodyZ = finiteOr(out.ParamBodyAngleZ, this.prevBodyZ);
    const bodyY = finiteOr(out.ParamBodyAngleY, this.prevBodyY);
    const breath = finiteOr(out.ParamBreath, this.prevBreath);
    const dAngleX = angleX - this.prevAngleX;
    const dAngleY = angleY - this.prevAngleY;
    const vx = (this.headRangeX === 1 ? dAngleX : dAngleX * this.headRangeX) / dt;
    const vy = (this.headRangeY === 1 ? dAngleY : dAngleY * this.headRangeY) / dt;
    const vbx = (bodyX - this.prevBodyX) / dt;
    const vbz = (bodyZ - this.prevBodyZ) / dt;
    // How fast the body is shifting on each axis. Capped, so one bad tracker frame cannot throw the chest.
    for (let axis = 0; axis < 3; axis++) {
      const speed = (bodyShift(out, axis) - this.shiftWas[axis]) / dt;
      this.shiftSpeed[axis] = Math.max(-MAX_SHIFT_SPEED, Math.min(MAX_SHIFT_SPEED, speed));
    }

    // Ambient subtle studio breeze so hair & ribbons never look completely frozen
    const breeze1 = Math.sin(this.simTime * 1.45) * 0.042 + Math.sin(this.simTime * 2.7) * 0.014;
    const breeze2 = Math.sin(this.simTime * 1.2 + 0.8) * 0.05;
    const aquatic =
      Math.sin(this.simTime * 1.35) * 0.14 +
      Math.sin(this.simTime * 0.68 + 1.1) * 0.06 +
      (out.ParamBreath - 0.5) * 0.12;

    // Optional real-device gravity & linear shake contribution (gyro mode)
    const extGravX =
      externalForce && Number.isFinite(externalForce.gravityX)
        ? Math.max(-1.2, Math.min(1.2, externalForce.gravityX))
        : 0;
    const extGravY =
      externalForce && Number.isFinite(externalForce.gravityY)
        ? Math.max(-1.2, Math.min(1.2, externalForce.gravityY))
        : 0;
    const extImpX =
      externalForce && Number.isFinite(externalForce.impulseX)
        ? Math.max(-1.5, Math.min(1.5, externalForce.impulseX))
        : 0;
    const extImpY =
      externalForce && Number.isFinite(externalForce.impulseY)
        ? Math.max(-1.5, Math.min(1.5, externalForce.impulseY))
        : 0;

    const signals = getPhysicsCache(this, this.chainSpecs).signalsScratch;
    signals.breeze1 = breeze1;
    signals.breeze2 = breeze2;
    signals.aquatic = aquatic;
    signals.gravityX = extGravX;
    signals.gravityY = extGravY;
    signals.shakeX = extImpX;
    signals.shakeY = extImpY;
    const params = out as unknown as Record<string, number>;
    const prev = this.prevParams;
    for (let ci = 0; ci < this.chainSpecs.length; ci++) {
      const spec = this.chainSpecs[ci];
      const gain =
        spec.intensity === 'cloth'
          ? config.clothIntensity
          : spec.intensity === 'jelly'
            ? config.eyeJellyIntensity
            : spec.intensity === 'ear'
              ? config.earBounce
              : 1;
      let target = 0;
      for (const t of spec.angle) {
        if (t.signal) {
          target += signals[t.signal] * t.weight;
        } else {
          const pId = t.param!;
          const v = params[pId];
          const c = t.center ?? physicsParamCenter(pId);
          const scale =
            pId === 'ParamAngleX'
              ? this.headRangeX
              : pId === 'ParamAngleY'
                ? this.headRangeY
                : pId === 'ParamAngleZ'
                  ? this.headRangeZ
                  : 1;
          const delta = Number.isFinite(v) ? v - c : 0;
          target += ((scale === 1 ? delta : delta * scale) / physicsParamRange(pId)) * t.weight;
        }
      }
      let impulse = 0;
      for (const t of spec.move) {
        if (t.signal) {
          impulse += signals[t.signal] * t.weight;
          continue;
        }
        const pId = t.param!;
        const v = params[pId];
        const cur = Number.isFinite(v) ? v : 0;
        const before = prev[pId] ?? cur;
        const scale =
          pId === 'ParamAngleX'
            ? this.headRangeX
            : pId === 'ParamAngleY'
              ? this.headRangeY
              : pId === 'ParamAngleZ'
                ? this.headRangeZ
                : 1;
        const delta = cur - before;
        let speed = (scale === 1 ? delta : delta * scale) / dt / physicsParamRange(pId);
        if (t.clamp !== undefined) speed = Math.max(-t.clamp, Math.min(t.clamp, speed));
        if (t.abs) speed = Math.abs(speed);
        impulse += speed * t.weight;
      }
      const peak = this.impulsePeak[spec.id] ?? 0;
      if (Math.abs(impulse) > peak) this.impulsePeak[spec.id] = Math.abs(impulse);
      if (spec.limit !== undefined) impulse = Math.max(-spec.limit, Math.min(spec.limit, impulse));
      const hairTuned = spec.tuning === 'hair';
      const hairStiffness = Number.isFinite(config.hairStiffness)
        ? Math.max(0, Math.min(4, config.hairStiffness))
        : 1;
      const hairDamping = Number.isFinite(config.hairDamping)
        ? Math.max(0, Math.min(4, config.hairDamping))
        : 1;
      const k = (spec.springs === 'user' ? hairStiffness : 1) * spec.stiffness;
      const d =
        (spec.springs === 'user' ? hairDamping : 1) *
        spec.damping *
        (hairTuned ? this.hairDampingScale : 1);
      this.chains[ci].stepInto(
        dt,
        target * gain,
        impulse * gain * (hairTuned ? this.hairImpulseScale : 1),
        k,
        d,
        this.stageScratch
      );
      const mix = spec.mix ?? 1;
      for (const o of spec.outputs) {
        const value = mix === 1 ? this.stageScratch[o.node] : this.stageScratch[o.node] * mix;
        (out as unknown as Record<string, number>)[o.param] =
          o.clamp !== undefined ? Math.max(-o.clamp, Math.min(o.clamp, value)) : value;
      }
    }

    this.stepBust(dt, out, config, vx, vy, vbx, vbz, extGravX, extGravY, extImpX, extImpY);
    this.prevAngleX = angleX;
    this.prevAngleY = angleY;
    this.prevBodyX = bodyX;
    this.prevBodyZ = bodyZ;
    this.prevBodyY = bodyY;
    this.rememberShift(out);
    this.prevBreath = breath;
    for (const spec of this.chainSpecs) {
      for (const t of spec.move) {
        if (!t.param) continue;
        const v = (out as unknown as Record<string, number>)[t.param];
        this.prevParams[t.param] = Number.isFinite(v) ? v : 0;
      }
    }
  }

  /**
   * Bust physics: an under-damped 2D mass-spring hung from the rib cage.
   *
   * The chest is the moving support; the soft tissue lags behind it. Body/breath velocity is
   * fed in as a driving force (same convention as the hair chains), so steady motion yields a
   * lag offset and stopping releases a decaying ~2 Hz jiggle. Outputs are normalized offsets in
   * rest-pose canvas axes (+Y = down) consumed by the renderer's local mesh-deform field.
   */
  private rememberShift(out: ParamValues): void {
    for (let axis = 0; axis < 3; axis++) this.shiftWas[axis] = bodyShift(out, axis);
  }

  private stepBust(
    dt: number,
    out: ParamValues,
    config: PhysicsConfig,
    vx: number,
    vy: number,
    vbx: number,
    vbz: number,
    extGravX = 0,
    extGravY = 0,
    extImpX = 0,
    extImpY = 0
  ): void {
    const intensity = Number.isFinite(config.bustIntensity) ? Math.max(0, config.bustIntensity) : 1;
    if (intensity <= 0.0001) {
      this.bustX = this.bustVX = this.bustY = this.bustVY = 0;
      out.ParamBustX = 0;
      out.ParamBustY = 0;
      return;
    }
    if (
      !Number.isFinite(this.bustX) ||
      !Number.isFinite(this.bustVX) ||
      !Number.isFinite(this.bustY) ||
      !Number.isFinite(this.bustVY)
    ) {
      this.bustX = this.bustVX = this.bustY = this.bustVY = 0;
    }
    const soft = Number.isFinite(config.bustSoftness)
      ? Math.max(0.4, Math.min(2, config.bustSoftness))
      : 1;
    const bodyY = finiteOr(out.ParamBodyAngleY, this.prevBodyY);
    const breath = finiteOr(out.ParamBreath, this.prevBreath);
    const bodyZ = finiteOr(out.ParamBodyAngleZ, 0);
    const safeVx = finiteOr(vx, 0);
    const safeVy = finiteOr(vy, 0);
    const safeVbx = finiteOr(vbx, 0);
    const safeVbz = finiteOr(vbz, 0);
    const safeExtGravX = finiteOr(extGravX, 0);
    const safeExtGravY = finiteOr(extGravY, 0);
    const safeExtImpX = finiteOr(extImpX, 0);
    const safeExtImpY = finiteOr(extImpY, 0);
    const vby = (bodyY - this.prevBodyY) / dt;
    const vBreath = (breath - this.prevBreath) / dt;

    const kY = 150 / (soft * soft);
    const kX = 118 / (soft * soft);
    const c = 5.2 / soft;

    // The chest lags behind whatever moves it. Rising (the body pitching, a breath in, the body
    // shifting up or toward the viewer) leaves it low, which is +y; swinging toward +x (the body
    // turning, rolling or shifting sideways) leaves it toward -x.
    const [shiftX, shiftY, shiftZ] = this.shiftSpeed;
    let fy = vby * 2.7 + vBreath * 13 + safeVy * 0.3 + shiftY * 18 + shiftZ * 11 + safeExtImpY * 22;
    let fx = -safeVbx * 1.45 - safeVbz * 1.8 - safeVx * 0.25 - shiftX * 16 - safeExtImpX * 18;
    // Clamp tracker spikes so a single noisy frame can't fling the mesh.
    // Decoupled from 1/soft^2 so softer chests do not clip earlier, and high
    // enough that 30 Hz sample-and-hold updates do not clip asymmetrically at 144 Hz.
    const fyMax = 150 * 1.8;
    const fxMax = 118 * 1.8;
    fy = fy > fyMax ? fyMax : fy < -fyMax ? -fyMax : fy;
    fx = fx > fxMax ? fxMax : fx < -fxMax ? -fxMax : fx;

    // Static gravity sag in the rolled body frame (local gravity gains a +X component).
    const targetX = (bodyZ / 12) * 0.22 + safeExtGravX * 0.26;
    const targetY = safeExtGravY * 0.16;

    const steps = dt > 0.025 ? 2 : 1;
    const h = dt / steps;
    const decay = Math.exp(-c * h);
    for (let i = 0; i < steps; i++) {
      this.bustVY += (fy + (targetY - this.bustY) * kY) * h;
      this.bustVY *= decay;
      this.bustY += this.bustVY * h;
      this.bustVX += (fx + (targetX - this.bustX) * kX) * h;
      this.bustVX *= decay;
      this.bustX += this.bustVX * h;
    }
    const lim = 1.6;
    if (this.bustY > lim) {
      this.bustY = lim;
      this.bustVY *= -0.3;
    } else if (this.bustY < -lim) {
      this.bustY = -lim;
      this.bustVY *= -0.3;
    }
    if (this.bustX > lim) {
      this.bustX = lim;
      this.bustVX *= -0.3;
    } else if (this.bustX < -lim) {
      this.bustX = -lim;
      this.bustVX *= -0.3;
    }

    // Pendulum arc: a sideways swing also lifts the tissue a little.
    const yArc = this.bustY - 0.12 * this.bustX * this.bustX;
    out.ParamBustX = Math.tanh(this.bustX * intensity);
    out.ParamBustY = Math.tanh(yArc * intensity);
  }
}
