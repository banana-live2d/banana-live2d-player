import type {
  FaceTrackingConfig,
  IPhoneBridgeStatus,
  ParamId,
  ParamValues,
  SharedStudioControl,
  TrackingTelemetry,
} from '../types/live2d.ts';
import { OneEuroFilter } from './bezierWarp.ts';
import { fineMouthFromTracking, tongueFromTracking } from './trackingMouth.ts';
import { computeArkitMouthCheekParams } from './arkitMouthCheek.ts';

export interface IPhoneEyeVector {
  x: number;
  y: number;
  z: number;
}

export interface IPhoneRawPacket {
  timestamp: number;
  hotkey: number;
  faceFound: boolean;
  rotation: { x: number; y: number; z: number };
  position: { x: number; y: number; z: number };
  eyeLeft: IPhoneEyeVector;
  eyeRight: IPhoneEyeVector;
  blendShapes: Record<string, number>;
  pps?: number;
}

export interface IPhoneEyeGazeCalibration {
  eyeLeftPitch: number;
  eyeLeftYaw: number;
  eyeRightPitch: number;
  eyeRightYaw: number;
  bsGazeLX: number;
  bsGazeLY: number;
  bsGazeRX: number;
  bsGazeRY: number;
}

interface CalibrationOffsets extends IPhoneEyeGazeCalibration {
  yaw: number;
  pitch: number;
  roll: number;
  posX: number;
  posY: number;
  posZ: number;
  jawOpen: number;
}

const ZERO_CALIBRATION: CalibrationOffsets = {
  yaw: 0,
  pitch: 0,
  roll: 0,
  posX: 0,
  posY: 0,
  posZ: 0,
  jawOpen: 0,
  eyeLeftPitch: 0,
  eyeLeftYaw: 0,
  eyeRightPitch: 0,
  eyeRightYaw: 0,
  bsGazeLX: 0,
  bsGazeLY: 0,
  bsGazeRX: 0,
  bsGazeRY: 0,
};

const VTS_HEAD_SPEC = Object.freeze({
  yawGain: 1.05,
  pitchGain: 1.05,
  rollGain: 1.0,
  maxDeg: 30,
});

const VTS_BODY_SPEC = Object.freeze({
  deadzone: 0.25,
  spanX: 6.0,
  spanY: 5.0,
  spanZ: 5.0,
  sensMin: 0.25,
  sensMax: 2.5,
  sensBase: 0.55,
  sensSlope: 0.45,
});

const VTS_EYE_SPEC = Object.freeze({
  yawFullDeg: 22,
  pitchFullDeg: 18,
  bsHorizontalGain: 1.8,
  bsVerticalGain: 1.25,
  freezeLo: 0.3,
  freezeHi: 0.55,
  maxConvergenceX: 0.5,
  maxDivergenceX: 0.2,
  maxDiffY: 0.25,
});

function clamp(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo <= 0 && hi >= 0 ? 0 : lo;
  const bounded = value < lo ? lo : value > hi ? hi : value;
  return bounded === 0 ? 0 : bounded;
}

type IPhoneBridgeStatusWithSeq = IPhoneBridgeStatus & { statusSeq?: number };

interface IPhoneTrackerRuntimeState {
  probeSeq: number;
  statusSeq: number | null;
  needsReprobeOnOpen: boolean;
}

const iphoneRuntimeStates = new WeakMap<IPhoneVtsTracker, IPhoneTrackerRuntimeState>();

function getIphoneRuntimeState(tracker: IPhoneVtsTracker): IPhoneTrackerRuntimeState {
  let state = iphoneRuntimeStates.get(tracker);
  if (!state) {
    state = { probeSeq: 0, statusSeq: null, needsReprobeOnOpen: false };
    iphoneRuntimeStates.set(tracker, state);
  }
  return state;
}

function acceptStatusSeq(
  state: IPhoneTrackerRuntimeState,
  status: IPhoneBridgeStatusWithSeq
): boolean {
  if (typeof status.statusSeq !== 'number' || !Number.isFinite(status.statusSeq)) {
    return true;
  }
  if (state.statusSeq !== null && status.statusSeq < state.statusSeq) {
    return false;
  }
  state.statusSeq = status.statusSeq;
  return true;
}

function mix(from: number, to: number, alpha: number): number {
  return from + (to - from) * alpha;
}

function safeNumber(value: number | undefined | null, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function readBlendshapeGaze(shapes: Readonly<Record<string, number>>): {
  lx: number;
  ly: number;
  rx: number;
  ry: number;
} {
  const { bsHorizontalGain: hGain, bsVerticalGain: vGain } = VTS_EYE_SPEC;
  return {
    lx: (safeNumber(shapes.eyeLookOutLeft) - safeNumber(shapes.eyeLookInLeft)) * hGain,
    ly: (safeNumber(shapes.eyeLookUpLeft) - safeNumber(shapes.eyeLookDownLeft)) * vGain,
    rx: (safeNumber(shapes.eyeLookInRight) - safeNumber(shapes.eyeLookOutRight)) * hGain,
    ry: (safeNumber(shapes.eyeLookUpRight) - safeNumber(shapes.eyeLookDownRight)) * vGain,
  };
}

/** Checks whether a TrueDepth eyeball vector carries a non-zero pitch or yaw reading. */
export function hasNonZeroEyeVector(eye: IPhoneEyeVector | undefined | null): boolean {
  if (!eye) return false;
  return Math.max(Math.abs(safeNumber(eye.x)), Math.abs(safeNumber(eye.y))) > 1e-4;
}

function projectBodyAxis(delta: number, span: number, gain: number): number {
  if (!Number.isFinite(delta)) return 0;
  const mag = Math.abs(delta);
  if (mag <= VTS_BODY_SPEC.deadzone) return 0;
  const shifted = Math.sign(delta) * (mag - VTS_BODY_SPEC.deadzone);
  return clamp(Math.tanh((shifted / span) * gain), -1, 1);
}

export interface IPhoneBodyPosition {
  posX: number;
  posY: number;
  posZ: number;
}

/** Projects calibrated VTS iOS 3D head translation onto normalized Live2D 6DoF body axes. */
export function mapIphoneBodyPosition(
  raw: { x: number; y: number; z: number },
  calibration: { posX: number; posY: number; posZ: number },
  headSensitivity: number,
  mirror: boolean
): IPhoneBodyPosition {
  const originX = safeNumber(calibration.posX);
  const originY = safeNumber(calibration.posY);
  const originZ = safeNumber(calibration.posZ);
  const curX = safeNumber(raw.x, originX);
  const curY = safeNumber(raw.y, originY);
  const curZ = safeNumber(raw.z, originZ);

  const sens = Number.isFinite(headSensitivity)
    ? clamp(headSensitivity, VTS_BODY_SPEC.sensMin, VTS_BODY_SPEC.sensMax)
    : 1;
  const gain = VTS_BODY_SPEC.sensBase + VTS_BODY_SPEC.sensSlope * sens;
  const xSign = mirror ? -1 : 1;

  return {
    posX: projectBodyAxis((curX - originX) * xSign, VTS_BODY_SPEC.spanX, gain),
    posY: projectBodyAxis(curY - originY, VTS_BODY_SPEC.spanY, gain),
    posZ: projectBodyAxis(originZ - curZ, VTS_BODY_SPEC.spanZ, gain),
  };
}

export interface IPhoneHeadAngles {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

/** Folds an angle difference in degrees into the half-open interval [-180, 180). */
export function wrapAngleDeltaDeg(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  let folded = deg - 360 * Math.floor((deg + 180) / 360);
  if (folded >= 180) folded -= 360;
  return folded === 0 ? 0 : folded;
}

/** Maps calibrated VTS iOS Euler head rotations (degrees) to Live2D head angles [-30, 30]. */
export function mapIphoneHeadAngles(
  raw: { yaw: number; pitch: number; roll: number },
  calibration: { yaw: number; pitch: number; roll: number },
  headSensitivity: number,
  mirror: boolean
): IPhoneHeadAngles {
  const dYaw = wrapAngleDeltaDeg(raw.yaw - calibration.yaw);
  const dPitch = wrapAngleDeltaDeg(raw.pitch - calibration.pitch);
  const dRoll = wrapAngleDeltaDeg(raw.roll - calibration.roll);
  const yawSign = mirror ? 1 : -1;
  const rollSign = mirror ? -1 : 1;

  return {
    yawDeg: clamp(
      dYaw * VTS_HEAD_SPEC.yawGain * headSensitivity * yawSign,
      -VTS_HEAD_SPEC.maxDeg,
      VTS_HEAD_SPEC.maxDeg
    ),
    pitchDeg: clamp(
      -dPitch * VTS_HEAD_SPEC.pitchGain * headSensitivity,
      -VTS_HEAD_SPEC.maxDeg,
      VTS_HEAD_SPEC.maxDeg
    ),
    rollDeg: clamp(
      dRoll * VTS_HEAD_SPEC.rollGain * headSensitivity * rollSign,
      -VTS_HEAD_SPEC.maxDeg,
      VTS_HEAD_SPEC.maxDeg
    ),
  };
}

export interface IPhoneEyeGazePair {
  x: number;
  y: number;
}

export interface IPhoneEyeGazeInput {
  eyeLeft?: IPhoneEyeVector | null;
  eyeRight?: IPhoneEyeVector | null;
  use3DEye: boolean;
  blendShapes: Record<string, number>;
  calibration: IPhoneEyeGazeCalibration;
  eyeSensitivity: number;
  mirror: boolean;
  lastOpenVtsL: IPhoneEyeGazePair | null;
  lastOpenVtsR: IPhoneEyeGazePair | null;
}

export interface IPhoneEyeGazeResult {
  gazeX: number;
  gazeY: number;
  diffX: number;
  diffY: number;
  vtsLiveL: IPhoneEyeGazePair;
  vtsLiveR: IPhoneEyeGazePair;
  freezeL: number;
  freezeR: number;
}

function sampleVtsEyeSpace(
  input: IPhoneEyeGazeInput,
  sens: number
): { left: IPhoneEyeGazePair; right: IPhoneEyeGazePair } {
  const cal = input.calibration;
  if (input.use3DEye) {
    const left: IPhoneEyeGazePair = {
      x: clamp(
        (wrapAngleDeltaDeg(safeNumber(input.eyeLeft?.y) - safeNumber(cal.eyeLeftYaw)) /
          VTS_EYE_SPEC.yawFullDeg) *
          sens,
        -1,
        1
      ),
      y: clamp(
        (-wrapAngleDeltaDeg(safeNumber(input.eyeLeft?.x) - safeNumber(cal.eyeLeftPitch)) /
          VTS_EYE_SPEC.pitchFullDeg) *
          sens,
        -1,
        1
      ),
    };
    const right: IPhoneEyeGazePair = {
      x: clamp(
        (wrapAngleDeltaDeg(safeNumber(input.eyeRight?.y) - safeNumber(cal.eyeRightYaw)) /
          VTS_EYE_SPEC.yawFullDeg) *
          sens,
        -1,
        1
      ),
      y: clamp(
        (-wrapAngleDeltaDeg(safeNumber(input.eyeRight?.x) - safeNumber(cal.eyeRightPitch)) /
          VTS_EYE_SPEC.pitchFullDeg) *
          sens,
        -1,
        1
      ),
    };
    return { left, right };
  }

  const bs = readBlendshapeGaze(input.blendShapes);
  return {
    left: {
      x: clamp((bs.lx - safeNumber(cal.bsGazeLX)) * sens, -1, 1),
      y: clamp((bs.ly - safeNumber(cal.bsGazeLY)) * sens, -1, 1),
    },
    right: {
      x: clamp((bs.rx - safeNumber(cal.bsGazeRX)) * sens, -1, 1),
      y: clamp((bs.ry - safeNumber(cal.bsGazeRY)) * sens, -1, 1),
    },
  };
}

function blinkFreezeWeight(blink: number): number {
  const span = VTS_EYE_SPEC.freezeHi - VTS_EYE_SPEC.freezeLo;
  return clamp((blink - VTS_EYE_SPEC.freezeLo) / span, 0, 1);
}

function blendOccludedEye(
  ownLive: IPhoneEyeGazePair,
  ownHold: IPhoneEyeGazePair | null,
  peerLive: IPhoneEyeGazePair,
  ownFreeze: number,
  peerFreeze: number
): IPhoneEyeGazePair {
  if (ownFreeze <= 0) return ownLive;
  const fallbackTarget =
    peerFreeze > 0
      ? ownHold
        ? { x: clamp(ownHold.x, -1, 1), y: clamp(ownHold.y, -1, 1) }
        : ownLive
      : peerLive;
  return {
    x: mix(ownLive.x, fallbackTarget.x, ownFreeze),
    y: mix(ownLive.y, fallbackTarget.y, ownFreeze),
  };
}

/**
 * Computes binocular gaze and per-eye differentials from VTS iOS 3D eyeball rotations
 * (falling back to ARKit eyeLook blendshapes) with bilateral blink hold and unilateral wink follow.
 */
export function mapIphoneEyeGaze(input: IPhoneEyeGazeInput): IPhoneEyeGazeResult {
  const sens = Number.isFinite(input.eyeSensitivity) ? Math.max(0, input.eyeSensitivity) : 1;
  const { left: vtsLiveL, right: vtsLiveR } = sampleVtsEyeSpace(input, sens);

  const freezeL = blinkFreezeWeight(safeNumber(input.blendShapes.eyeBlinkLeft));
  const freezeR = blinkFreezeWeight(safeNumber(input.blendShapes.eyeBlinkRight));

  const gatedL = blendOccludedEye(vtsLiveL, input.lastOpenVtsL, vtsLiveR, freezeL, freezeR);
  const gatedR = blendOccludedEye(vtsLiveR, input.lastOpenVtsR, vtsLiveL, freezeR, freezeL);

  const xSign = input.mirror ? 1 : -1;
  const [srcL, srcR] = input.mirror ? [gatedL, gatedR] : [gatedR, gatedL];
  const avatarLX = srcL.x * xSign;
  const avatarLY = srcL.y;
  const avatarRX = srcR.x * xSign;
  const avatarRY = srcR.y;

  return {
    gazeX: clamp((avatarLX + avatarRX) * 0.5, -1, 1),
    gazeY: clamp((avatarLY + avatarRY) * 0.5, -1, 1),
    diffX: clamp(
      (avatarLX - avatarRX) * 0.5,
      -VTS_EYE_SPEC.maxConvergenceX,
      VTS_EYE_SPEC.maxDivergenceX
    ),
    diffY: clamp((avatarLY - avatarRY) * 0.5, -VTS_EYE_SPEC.maxDiffY, VTS_EYE_SPEC.maxDiffY),
    vtsLiveL,
    vtsLiveR,
    freezeL,
    freezeR,
  };
}

function updateEyeHoldPair(
  current: IPhoneEyeGazePair | null,
  ownLive: IPhoneEyeGazePair,
  peerLive: IPhoneEyeGazePair,
  ownFreeze: number,
  peerFreeze: number
): IPhoneEyeGazePair | null {
  if (ownFreeze === 0) return ownLive;
  if (ownFreeze >= 1 && peerFreeze === 0) return peerLive;
  return current;
}

function iphoneChannelFilterScale(key: ParamId): readonly [number, number] {
  if (key === 'ParamEyeBallDiffX' || key === 'ParamEyeBallDiffY') return [1, 1];
  if (key.includes('Eye') || key.includes('Mouth')) return [1.75, 1.9];
  if (key.startsWith('ParamBodyPos')) return [0.78, 0.72];
  return [1, 1];
}

export interface IPhoneStreamCallbacks {
  onStatus?: (status: IPhoneBridgeStatus) => void;
  onControl?: (control: SharedStudioControl) => void;
  onHotkey?: (hotkey: number) => void;
}

/**
 * Direct Apple ARKit 52 face tracker consuming 60-FPS UDP packets from the
 * VTube Studio iOS app via the local Vite UDP-to-SSE bridge.
 */
export class IPhoneVtsTracker {
  private es: EventSource | null = null;
  private streamCallbacks: IPhoneStreamCallbacks | null = null;
  private latestPacket: IPhoneRawPacket | null = null;
  private lastPacketMs = 0;
  private lastStepMs = performance.now();
  private lastHotkey = -1;
  private lastHotkeyMs = 0;
  private bridgeAvailable = false;
  private requestSeq = 0;
  private pendingDisconnects = 0;
  private latestDisconnectSeq = 0;

  private calibration: CalibrationOffsets = { ...ZERO_CALIBRATION };
  private lastRawPose: CalibrationOffsets = { ...ZERO_CALIBRATION };
  private has3DEyeSignal = false;
  private lastOpenVtsL: IPhoneEyeGazePair | null = null;
  private lastOpenVtsR: IPhoneEyeGazePair | null = null;
  private filters = new Map<ParamId, OneEuroFilter>();
  private smoothed: Partial<ParamValues> = {};
  private hasPoseSample = false;
  private status: IPhoneBridgeStatus = {
    connected: false,
    receiving: false,
    iphoneIp: '',
    iphonePort: 21412,
    listenPort: 11125,
    pps: 0,
    pcIps: [],
    lastError: null,
  };

  private resetEyeTrackingState(): void {
    this.has3DEyeSignal = false;
    this.lastOpenVtsL = null;
    this.lastOpenVtsR = null;
  }

  /**
   * Probes whether the local Vite UDP bridge middleware is active.
   * Returns null silently on static-only hosts (e.g. Cloudflare Workers).
   */
  public async probeBridge(): Promise<IPhoneBridgeStatus | null> {
    if (typeof window === 'undefined' || typeof fetch === 'undefined') return null;
    const state = getIphoneRuntimeState(this);
    const seq = this.requestSeq;
    const probeSeq = ++state.probeSeq;
    try {
      const res = await fetch('/api/iphone/status', { cache: 'no-store' });
      const contentType = res.headers.get('content-type') || '';
      if (!res.ok || !contentType.includes('application/json')) {
        if (seq === this.requestSeq && probeSeq === state.probeSeq) {
          this.bridgeAvailable = false;
        }
        return null;
      }
      const data = (await res.json()) as IPhoneBridgeStatusWithSeq;
      if (typeof data.connected !== 'boolean') {
        if (seq === this.requestSeq && probeSeq === state.probeSeq) {
          this.bridgeAvailable = false;
        }
        return null;
      }
      if (seq !== this.requestSeq || probeSeq !== state.probeSeq) {
        return this.status;
      }
      this.bridgeAvailable = true;
      if (
        this.pendingDisconnects > 0 &&
        this.latestDisconnectSeq === this.requestSeq &&
        data.connected
      ) {
        return this.status;
      }
      if (!acceptStatusSeq(state, data)) {
        return this.status;
      }
      this.status = data;
      if (!data.connected) {
        this.resetLiveState();
      }
      return data;
    } catch {
      if (seq === this.requestSeq && probeSeq === state.probeSeq) {
        this.bridgeAvailable = false;
      }
      return null;
    }
  }

  public isBridgeAvailable(): boolean {
    return this.bridgeAvailable;
  }

  public subscribe(callbacks: IPhoneStreamCallbacks): void {
    this.unsubscribe();
    this.streamCallbacks = callbacks;
    if (typeof window === 'undefined' || typeof EventSource === 'undefined') return;

    const state = getIphoneRuntimeState(this);
    const es = new EventSource('/api/iphone/stream');
    this.es = es;

    es.addEventListener('open', () => {
      if (this.es !== es || !state.needsReprobeOnOpen) return;
      state.needsReprobeOnOpen = false;
      void this.probeBridge().then((st) => {
        if (st && this.es === es) {
          callbacks.onStatus?.(st);
        }
      });
    });

    es.addEventListener('status', (ev) => {
      if (this.es !== es) return;
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as IPhoneBridgeStatusWithSeq;
        this.bridgeAvailable = true;
        if (
          this.pendingDisconnects > 0 &&
          this.latestDisconnectSeq === this.requestSeq &&
          parsed.connected
        ) {
          return;
        }
        if (!acceptStatusSeq(state, parsed)) {
          return;
        }
        state.probeSeq += 1;
        this.status = parsed;
        if (!parsed.connected) {
          this.resetLiveState();
        }
        callbacks.onStatus?.(parsed);
      } catch {
        // ignore parse errors
      }
    });

    es.addEventListener('control', (ev) => {
      if (this.es !== es) return;
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as SharedStudioControl;
        callbacks.onControl?.(parsed);
      } catch {
        // ignore parse errors
      }
    });

    es.addEventListener('tracking', (ev) => {
      if (this.es !== es || !this.status.connected) return;
      try {
        const pkt = JSON.parse((ev as MessageEvent).data) as IPhoneRawPacket;
        this.latestPacket = pkt;
        this.lastPacketMs = performance.now();
        if (!this.status.receiving) {
          this.status = { ...this.status, receiving: true };
        }
        if (pkt.hotkey >= 1 && pkt.hotkey <= 8) {
          const now = performance.now();
          if (pkt.hotkey !== this.lastHotkey || now - this.lastHotkeyMs > 450) {
            this.lastHotkey = pkt.hotkey;
            this.lastHotkeyMs = now;
            callbacks.onHotkey?.(pkt.hotkey);
          }
        } else if (pkt.hotkey === -1) {
          this.lastHotkey = -1;
        }
      } catch {
        // ignore parse errors
      }
    });

    es.addEventListener('error', () => {
      if (this.es !== es) return;
      state.probeSeq += 1;
      state.needsReprobeOnOpen = true;
      const wasActive =
        this.status.connected ||
        this.status.receiving ||
        this.status.pps !== 0 ||
        this.status.lastError !== null ||
        this.latestPacket !== null;
      this.resetLiveState();
      if (es.readyState === 2) {
        state.statusSeq = null;
        this.bridgeAvailable = false;
      }
      if (wasActive) {
        this.status = {
          ...this.status,
          connected: false,
          receiving: false,
          pps: 0,
          lastError: null,
        };
        callbacks.onStatus?.(this.status);
      }
    });
  }

  private resetLiveState(): void {
    this.resetEyeTrackingState();
    this.latestPacket = null;
    this.lastPacketMs = 0;
    this.lastHotkey = -1;
    this.filters.clear();
    this.smoothed = {};
    this.hasPoseSample = false;
    this.lastRawPose = { ...this.calibration };
  }

  public unsubscribe(): void {
    const state = getIphoneRuntimeState(this);
    this.requestSeq += 1;
    state.probeSeq += 1;
    state.statusSeq = null;
    state.needsReprobeOnOpen = false;
    this.streamCallbacks = null;
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    this.status = {
      ...this.status,
      connected: false,
      receiving: false,
      pps: 0,
    };
    this.resetLiveState();
  }

  public async connectPhone(ip: string, port = 21412): Promise<IPhoneBridgeStatus> {
    const state = getIphoneRuntimeState(this);
    const seq = ++this.requestSeq;
    state.probeSeq += 1;
    const res = await fetch('/api/iphone/connect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ip: ip.trim(), port }),
    });
    const contentType = res.headers.get('content-type') || '';
    if (!contentType.includes('application/json')) {
      if (seq !== this.requestSeq) {
        return this.status;
      }
      throw new Error('BRIDGE_UNAVAILABLE');
    }
    const data = (await res.json()) as {
      ok: boolean;
      status?: IPhoneBridgeStatusWithSeq;
      error?: string;
    };
    if (!res.ok || !data.ok || !data.status) {
      if (seq !== this.requestSeq) {
        return this.status;
      }
      throw new Error(data.error || 'CONNECT_FAILED');
    }
    if (seq !== this.requestSeq) {
      return this.status;
    }
    const incomingSeq = data.status.statusSeq;
    if (
      typeof incomingSeq === 'number' &&
      Number.isFinite(incomingSeq) &&
      state.statusSeq !== null &&
      incomingSeq < state.statusSeq
    ) {
      return this.status;
    }
    if (this.streamCallbacks && (!this.es || this.es.readyState === 2)) {
      this.subscribe(this.streamCallbacks);
      state.needsReprobeOnOpen = true;
    }
    acceptStatusSeq(state, data.status);
    state.probeSeq += 1;
    this.resetLiveState();
    this.bridgeAvailable = true;
    this.status = data.status;
    return data.status;
  }

  public async disconnectPhone(): Promise<IPhoneBridgeStatus> {
    const state = getIphoneRuntimeState(this);
    const seq = ++this.requestSeq;
    state.probeSeq += 1;
    const disconnectedStatus: IPhoneBridgeStatus = {
      ...this.status,
      connected: false,
      receiving: false,
      pps: 0,
      lastError: null,
    };
    this.latestDisconnectSeq = seq;
    this.pendingDisconnects++;
    this.resetLiveState();
    this.status = disconnectedStatus;
    try {
      const res = await fetch('/api/iphone/disconnect', { method: 'POST' });
      const contentType = res.headers.get('content-type') || '';
      if (res.ok && contentType.includes('application/json')) {
        const data = (await res.json()) as { ok: boolean; status?: IPhoneBridgeStatusWithSeq };
        if (seq === this.requestSeq && data.ok && data.status) {
          if (acceptStatusSeq(state, data.status)) {
            state.probeSeq += 1;
            this.resetLiveState();
            this.status = {
              ...data.status,
              connected: false,
              receiving: false,
              pps: 0,
            };
          }
        }
      }
    } catch {
      if (seq === this.requestSeq) {
        this.bridgeAvailable = false;
      }
    } finally {
      this.pendingDisconnects--;
    }
    return this.status;
  }

  public async pushControl(patch: Partial<SharedStudioControl>): Promise<void> {
    if (!this.bridgeAvailable) return;
    try {
      await fetch('/api/iphone/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
    } catch {
      // ignore if local bridge server is stopped
    }
  }

  public calibrateNeutral(): void {
    if (!this.hasPoseSample) return;
    this.calibration = { ...this.lastRawPose };
    // Anchor blink-freeze holds to calibrated neutral (0, 0) so remaining closed frames right after
    // clicking Calibrate mid-blink stay centered instead of snapping to the occluded eye spike.
    this.lastOpenVtsL = { x: 0, y: 0 };
    this.lastOpenVtsR = { x: 0, y: 0 };
  }

  public isReceiving(): boolean {
    return (
      this.status.connected &&
      this.latestPacket !== null &&
      performance.now() - this.lastPacketMs < 1500
    );
  }

  public getStatus(): IPhoneBridgeStatus {
    return this.status;
  }

  public step(config: FaceTrackingConfig): {
    params: Partial<ParamValues> | null;
    telemetry: TrackingTelemetry;
  } {
    const now = performance.now();
    const fresh =
      this.status.connected && this.latestPacket !== null && now - this.lastPacketMs < 1500;
    const active = this.status.connected;

    if (!fresh || !this.latestPacket || !this.latestPacket.faceFound) {
      return {
        params: null,
        telemetry: {
          active,
          fps: fresh ? this.status.pps || this.latestPacket?.pps || 60 : 0,
          faceDetected: false,
          confidence: 0,
          headYaw: 0,
          headPitch: 0,
          headRoll: 0,
          jawOpen: 0,
          eyeBlinkL: 0,
          eyeBlinkR: 0,
          error: this.status.lastError ?? undefined,
        },
      };
    }

    const dt = clamp((now - this.lastStepMs) / 1000, 0.004, 0.1);
    this.lastStepMs = now;

    const packet = this.latestPacket;
    const shapes = packet.blendShapes;
    const prev = this.lastRawPose;

    const rawYaw = safeNumber(packet.rotation?.x, prev.yaw);
    const rawPitch = safeNumber(packet.rotation?.y, prev.pitch);
    const rawRoll = safeNumber(packet.rotation?.z, prev.roll);
    const rawPosX = safeNumber(packet.position?.x, prev.posX);
    const rawPosY = safeNumber(packet.position?.y, prev.posY);
    const rawPosZ = safeNumber(packet.position?.z, prev.posZ);
    const rawJaw = safeNumber(shapes.jawOpen, 0);

    if (hasNonZeroEyeVector(packet.eyeLeft) || hasNonZeroEyeVector(packet.eyeRight)) {
      this.has3DEyeSignal = true;
    }
    this.hasPoseSample = true;

    const mirror = config.mirror;
    const headSens = config.headSensitivity;
    const eyeSens = config.eyeSensitivity;
    const mouthSens = config.mouthSensitivity;
    const lateralSign: 1 | -1 = mirror ? 1 : -1;

    const gaze = mapIphoneEyeGaze({
      eyeLeft: packet.eyeLeft,
      eyeRight: packet.eyeRight,
      use3DEye: this.has3DEyeSignal,
      blendShapes: shapes,
      calibration: this.calibration,
      eyeSensitivity: eyeSens,
      mirror,
      lastOpenVtsL: this.lastOpenVtsL,
      lastOpenVtsR: this.lastOpenVtsR,
    });
    this.lastOpenVtsL = updateEyeHoldPair(
      this.lastOpenVtsL,
      gaze.vtsLiveL,
      gaze.vtsLiveR,
      gaze.freezeL,
      gaze.freezeR
    );
    this.lastOpenVtsR = updateEyeHoldPair(
      this.lastOpenVtsR,
      gaze.vtsLiveR,
      gaze.vtsLiveL,
      gaze.freezeR,
      gaze.freezeL
    );

    const bsGaze = readBlendshapeGaze(shapes);
    const leftOpen = gaze.freezeL === 0;
    const rightOpen = gaze.freezeR === 0;
    this.lastRawPose = {
      yaw: rawYaw,
      pitch: rawPitch,
      roll: rawRoll,
      posX: rawPosX,
      posY: rawPosY,
      posZ: rawPosZ,
      jawOpen: rawJaw,
      eyeLeftPitch: leftOpen ? safeNumber(packet.eyeLeft?.x) : prev.eyeLeftPitch,
      eyeLeftYaw: leftOpen ? safeNumber(packet.eyeLeft?.y) : prev.eyeLeftYaw,
      eyeRightPitch: rightOpen ? safeNumber(packet.eyeRight?.x) : prev.eyeRightPitch,
      eyeRightYaw: rightOpen ? safeNumber(packet.eyeRight?.y) : prev.eyeRightYaw,
      bsGazeLX: leftOpen ? bsGaze.lx : prev.bsGazeLX,
      bsGazeLY: leftOpen ? bsGaze.ly : prev.bsGazeLY,
      bsGazeRX: rightOpen ? bsGaze.rx : prev.bsGazeRX,
      bsGazeRY: rightOpen ? bsGaze.ry : prev.bsGazeRY,
    };

    const head = mapIphoneHeadAngles(
      { yaw: rawYaw, pitch: rawPitch, roll: rawRoll },
      this.calibration,
      headSens,
      mirror
    );
    const body = mapIphoneBodyPosition(
      { x: rawPosX, y: rawPosY, z: rawPosZ },
      this.calibration,
      headSens,
      mirror
    );
    const leanShiftX = clamp((rawPosX - this.calibration.posX) * 0.9 * (mirror ? -1 : 1), -8, 8);

    const blinkLeft = shapes.eyeBlinkLeft ?? 0;
    const blinkRight = shapes.eyeBlinkRight ?? 0;
    const eyeOpenLeft = clamp(
      1 - blinkLeft * 1.28 * eyeSens + (shapes.eyeWideLeft ?? 0) * 0.24,
      0,
      1.15
    );
    const eyeOpenRight = clamp(
      1 - blinkRight * 1.28 * eyeSens + (shapes.eyeWideRight ?? 0) * 0.24,
      0,
      1.15
    );

    const innerUp = shapes.browInnerUp ?? 0;
    const outerUpL = shapes.browOuterUpLeft ?? 0;
    const outerUpR = shapes.browOuterUpRight ?? 0;
    const downL = shapes.browDownLeft ?? 0;
    const downR = shapes.browDownRight ?? 0;
    const browYL = clamp((outerUpL * 0.65 + innerUp * 0.45 - downL * 1.05) * 1.15, -1, 1);
    const browYR = clamp((outerUpR * 0.65 + innerUp * 0.45 - downR * 1.05) * 1.15, -1, 1);
    const browAngleL = clamp((innerUp - downL) * 0.8, -1, 1);
    const browAngleR = clamp((innerUp - downR) * 0.8, -1, 1);
    const browFormL = clamp((outerUpL + innerUp * 0.45 - downL) * 0.75, -1, 1);
    const browFormR = clamp((outerUpR + innerUp * 0.45 - downR) * 0.75, -1, 1);

    const mouth = computeArkitMouthCheekParams({
      profile: 'iphone',
      blendShapes: shapes,
      calibratedJawOpen: this.calibration.jawOpen,
      mouthSensitivity: mouthSens,
      mirror,
    });
    const fine = fineMouthFromTracking(shapes, 'iphone', mouthSens, lateralSign);
    const tongue = tongueFromTracking(shapes.tongueOut ?? 0, mouthSens);

    const rawTargets: Partial<ParamValues> = {
      ParamAngleX: head.yawDeg,
      ParamAngleY: head.pitchDeg,
      ParamAngleZ: head.rollDeg,
      ParamBodyAngleX: clamp(head.yawDeg * 0.38 + leanShiftX * 0.5, -15, 15),
      ParamBodyAngleY: clamp(head.pitchDeg * 0.24, -10, 10),
      ParamBodyAngleZ: clamp(head.rollDeg * 0.44 + leanShiftX * 0.35, -12, 12),
      ParamBodyPosX: body.posX,
      ParamBodyPosY: body.posY,
      ParamBodyPosZ: body.posZ,
      ParamEyeLOpen: mirror ? eyeOpenLeft : eyeOpenRight,
      ParamEyeROpen: mirror ? eyeOpenRight : eyeOpenLeft,
      ParamEyeLSmile: mouth.eyeLSmile,
      ParamEyeRSmile: mouth.eyeRSmile,
      ParamEyeBallX: gaze.gazeX,
      ParamEyeBallY: gaze.gazeY,
      ParamEyeBallDiffX: gaze.diffX,
      ParamEyeBallDiffY: gaze.diffY,
      ParamBrowLY: mirror ? browYL : browYR,
      ParamBrowRY: mirror ? browYR : browYL,
      ParamBrowLAngle: mirror ? browAngleL : browAngleR,
      ParamBrowRAngle: mirror ? browAngleR : browAngleL,
      ParamBrowLForm: mirror ? browFormL : browFormR,
      ParamBrowRForm: mirror ? browFormR : browFormL,
      ParamMouthOpenY: mouth.mouthOpenY,
      ParamMouthForm: mouth.mouthForm,
      ParamMouthFunnel: mouth.mouthFunnel,
      ParamMouthPucker: mouth.mouthPucker,
      ParamMouthX: clamp(mouth.mouthX + fine.mouthSkewX, -1, 1),
      ParamCheekPuff: mouth.cheekPuff,
      ParamCheek: mouth.cheek,
      ParamMouthTongueOut: tongue,
      ParamMouthPress: fine.mouthPress,
      ParamMouthShrug: fine.mouthShrug,
      ParamMouthUpperUp: fine.mouthUpperUp,
      ParamMouthLowerDown: fine.mouthLowerDown,
      ParamNoseSneer: fine.noseSneer,
    };

    const smoothAmt = clamp(safeNumber(config.smoothing, 0.35), 0, 1);
    const cutoffBase = 0.85 + (1 - smoothAmt) * 4.2;
    const betaBase = 0.03 + (1 - smoothAmt) * 0.16;

    for (const paramKey of Object.keys(rawTargets) as ParamId[]) {
      const [cutoffMult, betaMult] = iphoneChannelFilterScale(paramKey);
      const minCutoff = cutoffBase * cutoffMult;
      const beta = betaBase * betaMult;
      let euro = this.filters.get(paramKey);
      if (!euro) {
        euro = new OneEuroFilter(minCutoff, beta);
        this.filters.set(paramKey, euro);
      } else {
        euro.setParams(minCutoff, beta);
      }
      this.smoothed[paramKey] = euro.filter(rawTargets[paramKey]!, dt);
    }

    return {
      params: this.smoothed,
      telemetry: {
        active: true,
        fps: this.status.pps || packet.pps || 60,
        faceDetected: true,
        confidence: 0.99,
        headYaw: head.yawDeg,
        headPitch: head.pitchDeg,
        headRoll: head.rollDeg,
        jawOpen: mouth.mouthOpenY,
        eyeBlinkL: clamp(blinkRight, 0, 1),
        eyeBlinkR: clamp(blinkLeft, 0, 1),
      },
    };
  }
}
