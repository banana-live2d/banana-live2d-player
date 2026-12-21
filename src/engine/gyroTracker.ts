import type { ParamValues, PhysicsExternalForce } from '../types/live2d';

export interface GyroTiltAngles {
  /** Forward/back screen-space tilt in degrees (+ = tilted top-away / looking up). */
  pitchDeg: number;
  /** Left/right screen-space tilt in degrees (+ = tilted right). */
  rollDeg: number;
}

export interface GyroMapInput {
  /** Calibrated relative left/right tilt in degrees. */
  rollDeg: number;
  /** Calibrated relative up/down tilt in degrees. */
  pitchDeg: number;
  /** High-pass lateral linear acceleration in m/s² (screen-space +X = right). */
  accelX?: number;
  /** High-pass vertical linear acceleration in m/s² (screen-space +Y = down). */
  accelY?: number;
  /** User sensitivity multiplier (default 1.0). */
  sensitivity?: number;
}

export interface GyroStepResult {
  params: Pick<
    ParamValues,
    | 'ParamAngleX'
    | 'ParamAngleY'
    | 'ParamAngleZ'
    | 'ParamBodyAngleX'
    | 'ParamBodyAngleY'
    | 'ParamBodyAngleZ'
    | 'ParamEyeBallX'
    | 'ParamEyeBallY'
    | 'ParamArmL'
    | 'ParamArmR'
  >;
  externalForce: PhysicsExternalForce;
}

export type GyroStartResult =
  | { ok: true }
  | { ok: false; reason: 'insecure_context' | 'unsupported' | 'denied' | 'cancelled' };

interface DeviceEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo <= 0 && hi >= 0 ? 0 : lo;
  return v < lo ? lo : v > hi ? hi : v;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

function gravityFromEulerDeg(pitchDeg: number, rollDeg: number): Vec3 {
  const p = pitchDeg * DEG_TO_RAD;
  const r = rollDeg * DEG_TO_RAD;
  return {
    x: Math.cos(p) * Math.sin(r),
    y: Math.sin(p),
    z: -Math.cos(p) * Math.cos(r),
  };
}

function relativeGravityTiltDeg(current: Vec3, origin: Vec3): GyroTiltAngles {
  // Build an orthonormal tangent basis (right, up) perpendicular to the calibrated
  // gravity unit vector so crossing beta = ±90 deg stays smooth with no Euler flip.
  let rx = 1 - origin.x * origin.x;
  let ry = -origin.x * origin.y;
  let rz = -origin.x * origin.z;
  let rLen = Math.hypot(rx, ry, rz);
  if (rLen < 1e-3) {
    // Origin points nearly along ±X (device resting on its side edge).
    rx = -origin.z;
    ry = 0;
    rz = origin.x;
    rLen = Math.hypot(rx, ry, rz);
  }
  if (rLen < 1e-6) {
    return { pitchDeg: 0, rollDeg: 0 };
  }
  rx /= rLen;
  ry /= rLen;
  rz /= rLen;

  // up = right × origin
  const ux = ry * origin.z - rz * origin.y;
  const uy = rz * origin.x - rx * origin.z;
  const uz = rx * origin.y - ry * origin.x;

  const dotRight = clamp(current.x * rx + current.y * ry + current.z * rz, -1, 1);
  const dotUp = clamp(current.x * ux + current.y * uy + current.z * uz, -1, 1);
  return {
    pitchDeg: Math.asin(dotUp) * RAD_TO_DEG,
    rollDeg: Math.asin(dotRight) * RAD_TO_DEG,
  };
}

interface GyroTrackerRuntimeState {
  originGravity: Vec3 | null;
  latestGravity: Vec3 | null;
  timeoutMs: number;
  watchdogSession: number;
  onVisibilityChange: (() => void) | null;
}

const gyroRuntimeStates = new WeakMap<DeviceGyroTracker, GyroTrackerRuntimeState>();

function getGyroRuntimeState(tracker: DeviceGyroTracker): GyroTrackerRuntimeState {
  let state = gyroRuntimeStates.get(tracker);
  if (!state) {
    state = {
      originGravity: null,
      latestGravity: null,
      timeoutMs: 1800,
      watchdogSession: 0,
      onVisibilityChange: null,
    };
    gyroRuntimeStates.set(tracker, state);
  }
  return state;
}

function softNormalize(value: number, scale: number): number {
  if (!Number.isFinite(value) || scale <= 0 || value === 0) return 0;
  return Math.tanh(value / scale);
}

/**
 * Wraps an angular difference (in degrees) into [-180, 180] so crossing +/-180 deg
 * never introduces discontinuous 360-degree jumps.
 */
export function wrapAngleDelta(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  return ((((deg + 180) % 360) + 360) % 360) - 180;
}

/**
 * Rotates raw device beta (front-back pitch) and gamma (left-right roll) into
 * the current screen orientation so tilting left/right always matches screen X/Y.
 */
export function projectTiltToScreen(
  rawPitchDeg: number,
  rawRollDeg: number,
  screenAngleDeg: number
): GyroTiltAngles {
  const safeAngle = Number.isFinite(screenAngleDeg) ? screenAngleDeg : 0;
  const rad = (safeAngle * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  // Screen basis in device coordinates for CCW screen rotation angle θ (0=portrait,
  // 90=landscape-left, 180=upside-down, 270/-90=landscape-right):
  // e_screenX = (cos θ, -sin θ), e_screenY = (sin θ, cos θ).
  const pitchDeg = rawPitchDeg * cosA - rawRollDeg * sinA;
  const rollDeg = rawRollDeg * cosA + rawPitchDeg * sinA;
  return { pitchDeg, rollDeg };
}

/**
 * Computes stable pitch/roll tilt angles (in degrees) from DeviceMotionEvent
 * `accelerationIncludingGravity` as a fallback when DeviceOrientationEvent is unavailable.
 */
export function computeGravityTiltFromAccel(
  ax: number | null | undefined,
  ay: number | null | undefined,
  az: number | null | undefined
): GyroTiltAngles | null {
  if (
    typeof ax !== 'number' ||
    typeof ay !== 'number' ||
    typeof az !== 'number' ||
    !Number.isFinite(ax) ||
    !Number.isFinite(ay) ||
    !Number.isFinite(az)
  ) {
    return null;
  }
  const mag = Math.hypot(ax, ay, az);
  if (mag < 1.0) return null;
  const horiz = Math.hypot(ax, az);
  const pitchDeg = (Math.atan2(-ay, horiz) * 180) / Math.PI;
  // Smoothly damp roll toward 0 near vertical posture where atan2(ax, -az) wraps ±180 deg.
  const rollWeight = clamp((horiz / mag - 0.02) / 0.18, 0, 1);
  const rollDeg = ((Math.atan2(ax, -az) * 180) / Math.PI) * rollWeight;
  return { pitchDeg, rollDeg };
}

/**
 * Projects linear acceleration (m/s^2) into screen-space (+X right, +Y down).
 */
export function projectAccelToScreen(
  ax: number,
  ay: number,
  screenAngleDeg: number
): { x: number; y: number } {
  const safeAngle = Number.isFinite(screenAngleDeg) ? screenAngleDeg : 0;
  const rad = (safeAngle * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  return {
    x: ax * cosA - ay * sinA,
    y: -(ay * cosA + ax * sinA),
  };
}

/**
 * Maps calibrated screen-space gyroscope/gravity tilt and linear acceleration
 * into natural head/body/eye parameters plus clamped physics gravity/shake forces.
 */
export function mapGyroTiltToLive2DParams(input: GyroMapInput): GyroStepResult {
  const sens = clamp(
    Number.isFinite(input.sensitivity) ? (input.sensitivity as number) : 1.0,
    0.35,
    2.2
  );

  // Apply gentle deadzone (0.8 deg) to eliminate hand micro-tremor at rest
  const deadzone = (deg: number) => {
    if (!Number.isFinite(deg)) return 0;
    const abs = Math.abs(deg);
    if (abs <= 0.8) return 0;
    return Math.sign(deg) * (abs - 0.8);
  };

  const roll = deadzone(input.rollDeg);
  const pitch = deadzone(input.pitchDeg);

  // Smooth saturation keeps extreme phone angles inside comfortable anime Live2D anatomy limits
  const nx = clamp(softNormalize(roll * sens, 30), -1, 1);
  const ny = clamp(softNormalize(-pitch * sens, 26), -1, 1);

  const ax = Number.isFinite(input.accelX) ? (input.accelX as number) : 0;
  const ay = Number.isFinite(input.accelY) ? (input.accelY as number) : 0;
  const impulseX = clamp(softNormalize(ax * sens, 7.5), -1.2, 1.2);
  const impulseY = clamp(softNormalize(ay * sens, 7.5), -1.2, 1.2);

  return {
    params: {
      ParamAngleX: nx * 24,
      ParamAngleY: ny * 18,
      ParamAngleZ: nx * -10.5,
      ParamBodyAngleX: nx * 9.5,
      ParamBodyAngleY: ny * 4.5,
      ParamBodyAngleZ: nx * -6.5,
      ParamEyeBallX: clamp(nx * 0.85, -1, 1),
      ParamEyeBallY: clamp(ny * 0.72, -1, 1),
      ParamArmL: clamp(-nx * 0.16 + ny * 0.08, -0.35, 0.35),
      ParamArmR: clamp(nx * 0.16 + ny * 0.08, -0.35, 0.35),
    },
    externalForce: {
      gravityX: clamp(nx, -1, 1),
      gravityY: clamp(-ny * 0.5, -0.6, 0.6),
      impulseX,
      impulseY,
    },
  };
}

function getScreenOrientationAngle(): number {
  if (typeof window === 'undefined') return 0;
  const so = window.screen?.orientation;
  if (so && typeof so.angle === 'number' && Number.isFinite(so.angle)) {
    return so.angle;
  }
  const legacy = (window as unknown as { orientation?: number }).orientation;
  return typeof legacy === 'number' && Number.isFinite(legacy) ? legacy : 0;
}

/**
 * Browser DeviceOrientation + DeviceMotion tracker with:
 * - iOS 13+ synchronous-in-gesture permission request
 * - Automatic gravity-vector fallback when DeviceOrientation is absent
 * - Screen orientation compensation (portrait / landscape)
 * - Automatic neutral posture calibration + on-demand recenter
 * - Exponential smoothing + linear shake impulse decay
 * - Desktop / sensorless watchdog timeout
 */
export class DeviceGyroTracker {
  private running = false;
  private sessionSeq = 0;
  private orientationSeen = false;
  private hasReading = false;
  private originPitch: number | null = null;
  private originRoll: number | null = null;
  private latestRawPitch = 0;
  private latestRawRoll = 0;
  private targetPitch = 0;
  private targetRoll = 0;
  private smoothPitch = 0;
  private smoothRoll = 0;
  private impulseX = 0;
  private impulseY = 0;
  private prevGravX: number | null = null;
  private prevGravY: number | null = null;
  private watchdogTimer: number | null = null;
  private onUnavailableCb: (() => void) | null = null;
  private onFirstReadingCb: (() => void) | null = null;

  public isRunning(): boolean {
    return this.running;
  }

  public hasSensorReading(): boolean {
    return this.hasReading;
  }

  /**
   * Must be invoked directly inside a user click/tap handler so iOS Safari
   * permits `requestPermission()` without throwing a gesture error.
   */
  public async start(callbacks?: {
    onUnavailable?: () => void;
    onFirstReading?: () => void;
    timeoutMs?: number;
  }): Promise<GyroStartResult> {
    if (typeof window === 'undefined') {
      return { ok: false, reason: 'unsupported' };
    }
    if (window.isSecureContext === false) {
      return { ok: false, reason: 'insecure_context' };
    }

    const OrientationCtor = (
      window as unknown as { DeviceOrientationEvent?: DeviceEventWithPermission }
    ).DeviceOrientationEvent;
    const MotionCtor = (window as unknown as { DeviceMotionEvent?: DeviceEventWithPermission })
      .DeviceMotionEvent;

    if (!OrientationCtor && !MotionCtor) {
      return { ok: false, reason: 'unsupported' };
    }

    // Invalidate any prior session or pending permission request synchronously
    // so iOS 13+ requestPermission() still executes inside the user gesture tick.
    this.detachAndReset();
    const session = ++this.sessionSeq;

    // Request iOS 13+ permissions synchronously within the user gesture tick
    const permissionChecks: Array<Promise<'granted' | 'denied'>> = [];
    if (typeof OrientationCtor?.requestPermission === 'function') {
      try {
        permissionChecks.push(OrientationCtor.requestPermission());
      } catch (err) {
        permissionChecks.push(Promise.reject(err));
      }
    }
    if (typeof MotionCtor?.requestPermission === 'function') {
      try {
        permissionChecks.push(MotionCtor.requestPermission());
      } catch (err) {
        permissionChecks.push(Promise.reject(err));
      }
    }

    if (permissionChecks.length > 0) {
      const results = await Promise.allSettled(permissionChecks);
      if (session !== this.sessionSeq) {
        return { ok: false, reason: 'cancelled' };
      }
      const anyGranted = results.some((r) => r.status === 'fulfilled' && r.value === 'granted');
      if (!anyGranted) {
        return { ok: false, reason: 'denied' };
      }
    }

    this.running = true;
    this.onUnavailableCb = callbacks?.onUnavailable ?? null;
    this.onFirstReadingCb = callbacks?.onFirstReading ?? null;

    window.addEventListener('deviceorientation', this.handleOrientation);
    window.addEventListener('devicemotion', this.handleMotion);
    window.addEventListener('orientationchange', this.handleScreenOrientationChange);
    window.screen?.orientation?.addEventListener?.('change', this.handleScreenOrientationChange);

    const state = getGyroRuntimeState(this);
    const timeoutMs = callbacks?.timeoutMs ?? 1800;
    state.timeoutMs = timeoutMs;
    state.watchdogSession = session;

    const armWatchdog = () => {
      if (this.watchdogTimer !== null && typeof window !== 'undefined') {
        window.clearTimeout?.(this.watchdogTimer);
        this.watchdogTimer = null;
      }
      if (!this.running || this.hasReading || this.sessionSeq !== session) return;
      if (typeof document !== 'undefined' && document.hidden) return;
      this.watchdogTimer = window.setTimeout(() => {
        if (
          this.running &&
          !this.hasReading &&
          this.sessionSeq === session &&
          !(typeof document !== 'undefined' && document.hidden)
        ) {
          const cb = this.onUnavailableCb;
          this.stop();
          cb?.();
        }
      }, timeoutMs);
    };

    const onVisibilityChange = () => {
      if (!this.running || this.hasReading || this.sessionSeq !== session) return;
      if (typeof document !== 'undefined' && document.hidden) {
        if (this.watchdogTimer !== null && typeof window !== 'undefined') {
          window.clearTimeout?.(this.watchdogTimer);
          this.watchdogTimer = null;
        }
      } else {
        armWatchdog();
      }
    };
    state.onVisibilityChange = onVisibilityChange;
    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('visibilitychange', onVisibilityChange);
    }

    armWatchdog();

    return { ok: true };
  }

  public stop(): void {
    this.sessionSeq += 1;
    this.detachAndReset();
  }

  private detachAndReset(): void {
    const state = getGyroRuntimeState(this);
    if (
      state.onVisibilityChange &&
      typeof document !== 'undefined' &&
      typeof document.removeEventListener === 'function'
    ) {
      document.removeEventListener('visibilitychange', state.onVisibilityChange);
    }
    state.onVisibilityChange = null;
    state.originGravity = null;
    state.latestGravity = null;
    if (this.watchdogTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout?.(this.watchdogTimer);
      this.watchdogTimer = null;
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener?.('deviceorientation', this.handleOrientation);
      window.removeEventListener?.('devicemotion', this.handleMotion);
      window.removeEventListener?.('orientationchange', this.handleScreenOrientationChange);
      window.screen?.orientation?.removeEventListener?.(
        'change',
        this.handleScreenOrientationChange
      );
    }
    this.running = false;
    this.orientationSeen = false;
    this.hasReading = false;
    this.originPitch = null;
    this.originRoll = null;
    this.latestRawPitch = 0;
    this.latestRawRoll = 0;
    this.targetPitch = 0;
    this.targetRoll = 0;
    this.smoothPitch = 0;
    this.smoothRoll = 0;
    this.impulseX = 0;
    this.impulseY = 0;
    this.prevGravX = null;
    this.prevGravY = null;
    this.onUnavailableCb = null;
    this.onFirstReadingCb = null;
  }

  public calibrateNeutral(): void {
    const state = getGyroRuntimeState(this);
    if (this.hasReading) {
      this.originPitch = this.latestRawPitch;
      this.originRoll = this.latestRawRoll;
      state.originGravity = state.latestGravity
        ? { ...state.latestGravity }
        : gravityFromEulerDeg(this.latestRawPitch, this.latestRawRoll);
      this.latestRawPitch = 0;
      this.latestRawRoll = 0;
      this.targetPitch = 0;
      this.targetRoll = 0;
    } else {
      this.originPitch = null;
      this.originRoll = null;
      state.originGravity = null;
    }
  }

  public step(dtRaw: number, sensitivity = 1.0): GyroStepResult {
    const dt = Number.isFinite(dtRaw) ? clamp(dtRaw, 0.001, 0.05) : 1 / 60;
    if (!Number.isFinite(this.smoothPitch)) this.smoothPitch = 0;
    if (!Number.isFinite(this.smoothRoll)) this.smoothRoll = 0;
    if (!Number.isFinite(this.impulseX)) this.impulseX = 0;
    if (!Number.isFinite(this.impulseY)) this.impulseY = 0;
    const alpha = 1 - Math.exp(-10.5 * dt);
    this.smoothPitch += (this.targetPitch - this.smoothPitch) * alpha;
    this.smoothRoll += (this.targetRoll - this.smoothRoll) * alpha;

    // Rapidly decay linear shake impulses so jiggles settle naturally
    const impulseDecay = Math.exp(-8.0 * dt);
    this.impulseX *= impulseDecay;
    this.impulseY *= impulseDecay;

    return mapGyroTiltToLive2DParams({
      rollDeg: this.smoothRoll,
      pitchDeg: this.smoothPitch,
      accelX: this.impulseX,
      accelY: this.impulseY,
      sensitivity,
    });
  }

  private applyRawOrientation(pitchDeg: number, rollDeg: number): void {
    const session = this.sessionSeq;
    const state = getGyroRuntimeState(this);
    const currentGravity = gravityFromEulerDeg(pitchDeg, rollDeg);

    this.latestRawPitch = pitchDeg;
    this.latestRawRoll = rollDeg;
    state.latestGravity = currentGravity;

    if (!this.hasReading) {
      this.hasReading = true;
      if (this.watchdogTimer !== null && typeof window !== 'undefined') {
        window.clearTimeout(this.watchdogTimer);
        this.watchdogTimer = null;
      }
      this.onFirstReadingCb?.();
      if (session !== this.sessionSeq || !this.running) {
        return;
      }
    }

    if (this.originPitch === null || this.originRoll === null || state.originGravity === null) {
      this.originPitch = pitchDeg;
      this.originRoll = rollDeg;
      state.originGravity = currentGravity;
    }

    const rel = relativeGravityTiltDeg(currentGravity, state.originGravity);
    const screenTilt = projectTiltToScreen(rel.pitchDeg, rel.rollDeg, getScreenOrientationAngle());
    this.targetPitch = clamp(screenTilt.pitchDeg, -65, 65);
    this.targetRoll = clamp(screenTilt.rollDeg, -65, 65);
  }

  private handleOrientation = (e: DeviceOrientationEvent): void => {
    if (!this.running || document.hidden) return;
    if (
      typeof e.beta !== 'number' ||
      typeof e.gamma !== 'number' ||
      !Number.isFinite(e.beta) ||
      !Number.isFinite(e.gamma)
    ) {
      return;
    }
    this.orientationSeen = true;
    this.applyRawOrientation(e.beta, e.gamma);
  };

  private handleMotion = (e: DeviceMotionEvent): void => {
    if (!this.running || document.hidden) return;

    // 1. Linear acceleration drives subtle physical bounce on hair, ahoge, cloth & bust
    const lin = e.acceleration;
    const screenAngle = getScreenOrientationAngle();
    if (
      lin &&
      typeof lin.x === 'number' &&
      typeof lin.y === 'number' &&
      Number.isFinite(lin.x) &&
      Number.isFinite(lin.y)
    ) {
      const proj = projectAccelToScreen(lin.x, lin.y, screenAngle);
      this.impulseX = clamp(this.impulseX + proj.x * 0.45, -14, 14);
      this.impulseY = clamp(this.impulseY + proj.y * 0.45, -14, 14);
    } else if (
      e.accelerationIncludingGravity &&
      typeof e.accelerationIncludingGravity.x === 'number' &&
      typeof e.accelerationIncludingGravity.y === 'number' &&
      Number.isFinite(e.accelerationIncludingGravity.x) &&
      Number.isFinite(e.accelerationIncludingGravity.y)
    ) {
      const gx = e.accelerationIncludingGravity.x;
      const gy = e.accelerationIncludingGravity.y;
      if (this.prevGravX !== null && this.prevGravY !== null) {
        const proj = projectAccelToScreen(gx - this.prevGravX, gy - this.prevGravY, screenAngle);
        this.impulseX = clamp(this.impulseX + proj.x * 0.4, -14, 14);
        this.impulseY = clamp(this.impulseY + proj.y * 0.4, -14, 14);
      }
      this.prevGravX = gx;
      this.prevGravY = gy;
    }

    // 2. Fallback gravity tilt when DeviceOrientationEvent is absent
    if (!this.orientationSeen && e.accelerationIncludingGravity) {
      const g = e.accelerationIncludingGravity;
      if (
        typeof g.x === 'number' &&
        typeof g.y === 'number' &&
        typeof g.z === 'number' &&
        Number.isFinite(g.x) &&
        Number.isFinite(g.y) &&
        Number.isFinite(g.z)
      ) {
        const mag = Math.hypot(g.x, g.y, g.z);
        if (mag >= 1.0) {
          const session = this.sessionSeq;
          const state = getGyroRuntimeState(this);
          const currentGravity: Vec3 = { x: g.x / mag, y: -g.y / mag, z: g.z / mag };
          const tilt = computeGravityTiltFromAccel(g.x, g.y, g.z);
          if (tilt) {
            this.latestRawPitch = tilt.pitchDeg;
            this.latestRawRoll = tilt.rollDeg;
            state.latestGravity = currentGravity;
            if (!this.hasReading) {
              this.hasReading = true;
              if (this.watchdogTimer !== null && typeof window !== 'undefined') {
                window.clearTimeout(this.watchdogTimer);
                this.watchdogTimer = null;
              }
              this.onFirstReadingCb?.();
              if (session !== this.sessionSeq || !this.running) return;
            }
            if (
              this.originPitch === null ||
              this.originRoll === null ||
              state.originGravity === null
            ) {
              this.originPitch = tilt.pitchDeg;
              this.originRoll = tilt.rollDeg;
              state.originGravity = currentGravity;
            }
            const rel = relativeGravityTiltDeg(currentGravity, state.originGravity);
            const screenTilt = projectTiltToScreen(rel.pitchDeg, rel.rollDeg, screenAngle);
            this.targetPitch = clamp(screenTilt.pitchDeg, -65, 65);
            this.targetRoll = clamp(screenTilt.rollDeg, -65, 65);
          }
        }
      }
    }
  };

  private handleScreenOrientationChange = (): void => {
    if (!this.running) return;
    getGyroRuntimeState(this).originGravity = null;
    this.originPitch = null;
    this.originRoll = null;
    this.prevGravX = null;
    this.prevGravY = null;
  };
}
