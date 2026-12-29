import type { FaceLandmarker, FaceLandmarkerResult } from '@mediapipe/tasks-vision';
import type {
  FaceTrackingConfig,
  ParamId,
  ParamValues,
  TrackingTelemetry,
  WebcamFpsLimit,
} from '../types/live2d.ts';
import { OneEuroFilter } from './bezierWarp.ts';
import { computeEyeAndGazeParams } from './petFaceCompensation.ts';
import { fineMouthFromTracking } from './trackingMouth.ts';
import { computeArkitMouthCheekParams } from './arkitMouthCheek.ts';
import { wrapAngleDeltaDeg } from './iphoneTracker.ts';
import { normalizeWebcamFpsLimit } from './webcamFramePacing.ts';

interface CalibrationOffsets {
  yaw: number;
  pitch: number;
  roll: number;
  mouthOpen: number;
  posX?: number;
  posY?: number;
  posZ?: number;
  gazeX?: number;
  gazeY?: number;
  blinkL?: number;
  blinkR?: number;
}

const WASM_LOCAL = './mediapipe/wasm';
const MODEL_LOCAL = './mediapipe/face_landmarker.task';
export const DEFAULT_MEDIAPIPE_WASM_PATH = WASM_LOCAL;
export const DEFAULT_MEDIAPIPE_MODEL_PATH = MODEL_LOCAL;

export interface WebcamFaceTrackerOptions {
  /** Path or URL to the MediaPipe tasks-vision WASM directory. Defaults to './mediapipe/wasm'. */
  wasmPath?: string;
  /** Path or URL to face_landmarker.task. Defaults to './mediapipe/face_landmarker.task'. */
  modelAssetPath?: string;
  /** Opens the camera on every `start()`, for example to add a `deviceId`. Defaults to `navigator.mediaDevices.getUserMedia`. */
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
}

const DEFAULT_WEBCAM_DEPTH_Z = -40;

/** `v` within [lo, hi]. NaN and infinities give 0, or `lo` where 0 is out of range. */
function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo > 0 || hi < 0 ? lo : 0;
  // Adding 0 turns -0 into 0.
  return Math.min(hi, Math.max(lo, v)) + 0;
}

const finiteOrUndefined = (v: number): number | undefined => (Number.isFinite(v) ? v : undefined);

interface FaceTrackerRuntimeState {
  attachSeq: number;
  rvfcToken: number;
  captureFpsLimit: WebcamFpsLimit;
  /** Frame rate last requested from the live camera track, or null when none is confirmed. */
  requestedCaptureFps: number | null;
  applyFpsToken: number;
  applyingCaptureFpsStream: MediaStream | null;
  applyingCaptureFpsPromise: Promise<void> | null;
  /** Camera frames per second that reach the page, 0 until a full measuring window has passed. */
  cameraFps: number;
  cameraFpsFrames: number;
  cameraFpsSince: number;
  lastCameraFrameAt: number;
  /** Aspect ratio of the frames the position baseline belongs to, 0 before the first pose. */
  poseAspect: number;
  /** Parameters handed to the host, moving from `blendFrom` to the newest detection. */
  shown: Partial<ParamValues>;
  blendFrom: Partial<ParamValues>;
  blendStartMs: number;
  blendMs: number;
  /** Average time between detections, 0 before the first gap. */
  detectionGapMs: number;
  lastCallMs: number;
}

const faceTrackerRuntimeStates = new WeakMap<WebcamFaceTracker, FaceTrackerRuntimeState>();

function getFaceTrackerRuntimeState(tracker: WebcamFaceTracker): FaceTrackerRuntimeState {
  let state = faceTrackerRuntimeStates.get(tracker);
  if (!state) {
    state = {
      attachSeq: 0,
      rvfcToken: 0,
      captureFpsLimit: 0,
      requestedCaptureFps: null,
      applyFpsToken: 0,
      applyingCaptureFpsStream: null,
      applyingCaptureFpsPromise: null,
      cameraFps: 0,
      cameraFpsFrames: 0,
      cameraFpsSince: -1,
      lastCameraFrameAt: -1,
      poseAspect: 0,
      shown: {},
      blendFrom: {},
      blendStartMs: 0,
      blendMs: 0,
      detectionGapMs: 0,
      lastCallMs: 0,
    };
    faceTrackerRuntimeStates.set(tracker, state);
  }
  return state;
}

/** Camera rate to ask for: only a 30 FPS cap keeps the camera at 30, 60 and unlimited ask for 60. */
function captureFpsFor(limit: WebcamFpsLimit): number {
  return limit === 30 ? 30 : 60;
}

function createCameraConstraints(captureFps: number): MediaTrackConstraints {
  const constraints: MediaTrackConstraints = {
    width: { ideal: 640 },
    height: { ideal: 480 },
    facingMode: 'user',
    frameRate: { ideal: captureFps },
  };
  if (captureFps > 30) {
    // Many webcams only reach 60 FPS at 720p, where the ideal size alone would still pick
    // 640x480 at 30. An advanced set is skipped, not rejected, when the camera cannot meet it.
    constraints.advanced = [
      {
        width: { min: 640, max: 1920 },
        height: { min: 480, max: 1080 },
        frameRate: { min: 50 },
      },
    ];
  }
  return constraints;
}

function resetCameraFps(state: FaceTrackerRuntimeState): void {
  state.cameraFps = 0;
  state.cameraFpsFrames = 0;
  state.cameraFpsSince = -1;
  state.lastCameraFrameAt = -1;
}

function measureCameraFps(state: FaceTrackerRuntimeState, now: number, frames: number): void {
  state.lastCameraFrameAt = performance.now();
  const elapsed = now - state.cameraFpsSince;
  const counted = frames - state.cameraFpsFrames;
  if (state.cameraFpsSince >= 0 && elapsed >= 0 && elapsed < 1000 && counted >= 0) return;
  // A longer gap is a hidden tab or a stalled camera, not a slow one: start a new window.
  if (state.cameraFpsSince >= 0 && elapsed >= 1000 && elapsed <= 2000 && counted > 0) {
    state.cameraFps = Math.round((counted * 1000) / elapsed);
  }
  state.cameraFpsSince = now;
  state.cameraFpsFrames = frames;
}

/** Longest gap between detections that is still filled in; a longer one would only add delay. */
const MAX_BLEND_MS = 100;

/**
 * Starts moving the shown parameters to a new detection, over the average time between detections:
 * the last gap alone is uneven, and ending early would hold the head still for a frame. A host
 * that draws no frame between two detections gets each one at once, with no added delay.
 */
function startBlend(
  state: FaceTrackerRuntimeState,
  previousDetectionMs: number,
  previousCallMs: number,
  now: number
): void {
  const gap = Math.min(now - previousDetectionMs, MAX_BLEND_MS);
  state.detectionGapMs = state.detectionGapMs
    ? state.detectionGapMs + (gap - state.detectionGapMs) * 0.2
    : gap;
  state.blendFrom = { ...state.shown };
  state.blendStartMs = previousCallMs;
  state.blendMs = previousCallMs > previousDetectionMs ? state.detectionGapMs : 0;
}

function stepBlend(
  state: FaceTrackerRuntimeState,
  target: Partial<ParamValues>,
  now: number
): Partial<ParamValues> {
  const progress = state.blendMs > 0 ? clamp((now - state.blendStartMs) / state.blendMs, 0, 1) : 1;
  for (const key of Object.keys(target) as ParamId[]) {
    const to = target[key] as number;
    const from = state.blendFrom[key] ?? to;
    state.shown[key] = progress === 1 ? to : from + (to - from) * progress;
  }
  return state.shown;
}

function createIdleTelemetry(active: boolean, fps: number, cameraFps?: number): TrackingTelemetry {
  return {
    active,
    fps,
    ...(cameraFps === undefined ? {} : { cameraFps }),
    faceDetected: false,
    confidence: 0,
    headYaw: 0,
    headPitch: 0,
    headRoll: 0,
    jawOpen: 0,
    eyeBlinkL: 0,
    eyeBlinkR: 0,
  };
}

function idleResult(
  active: boolean,
  fps: number,
  cameraFps?: number
): { params: null; telemetry: TrackingTelemetry } {
  return { params: null, telemetry: createIdleTelemetry(active, fps, cameraFps) };
}

/**
 * Whether the element holds a picture MediaPipe can take. Right after a stream is attached,
 * browsers may report a decoded frame of size 0, on which detection fails.
 */
export function isVideoFrameReady(
  video: Pick<HTMLVideoElement, 'readyState' | 'videoWidth' | 'videoHeight'> | null | undefined
): boolean {
  if (!video || !(video.readyState >= 2)) return false;
  return [video.videoWidth, video.videoHeight].every((side) => Number.isFinite(side) && side > 0);
}

/**
 * Timestamp for the next detection, in whole milliseconds. MediaPipe wants them to rise strictly
 * over the life of a landmarker, while browser clocks are coarse and can repeat. A negative or
 * non-finite `lastTimestampMs` means there was no detection yet.
 */
export function computeMonotonicVideoTimestampMs(nowMs: number, lastTimestampMs: number): number {
  const hasLast = Number.isFinite(lastTimestampMs) && lastTimestampMs >= 0;
  const earliest = hasLast ? Math.floor(lastTimestampMs) + 1 : 0;
  return Number.isFinite(nowMs) ? Math.max(earliest, Math.floor(nowMs)) : earliest;
}

const WEBCAM_HEAD_SPEC = Object.freeze({
  yawGain: 1.18,
  pitchGain: 1.28,
  rollGain: 1.08,
  maxDeg: 30,
});

const WEBCAM_BODY_SPEC = Object.freeze({
  minBaselineDist: 15,
  minCurrentDist: 10,
  sensMin: 0.25,
  sensMax: 2.5,
  sensBase: 0.55,
  sensSlope: 0.45,
  deadzoneXY: 0.025,
  deadzoneZ: 0.035,
  spanX: 0.24,
  spanY: 0.2,
  spanZ: 0.3,
  yawDampStartDeg: 12,
  yawDampSpanDeg: 18,
  yawDampMax: 0.45,
});

const RAD_TO_DEG = 180 / Math.PI;

function projectWebcamAxis(value: number, floor: number, span: number, gain: number): number {
  if (!Number.isFinite(value)) return 0;
  const mag = Math.abs(value);
  if (mag <= floor) return 0;
  const shifted = Math.sign(value) * (mag - floor);
  return clamp(Math.tanh((shifted / span) * gain), -1, 1);
}

function isValidPoseMatrix(matrix: Float32Array | number[] | undefined): boolean {
  if (!matrix || matrix.length < 16) return false;
  for (let i = 0; i < matrix.length; i++) {
    if (!Number.isFinite(matrix[i])) return false;
  }
  return true;
}

/** Reads the camera-space translation vector from a column-major 4x4 transformation matrix. */
export function matrixToTranslation(m: Float32Array | number[]): {
  x: number;
  y: number;
  z: number;
} {
  if (m.length < 16) {
    return { x: 0, y: 0, z: DEFAULT_WEBCAM_DEPTH_Z };
  }
  const tx = Number.isFinite(m[12]) ? m[12] : 0;
  const ty = Number.isFinite(m[13]) ? m[13] : 0;
  const tz = Number.isFinite(m[14]) && m[14] !== 0 ? m[14] : DEFAULT_WEBCAM_DEPTH_Z;
  return { x: tx, y: ty, z: tz };
}

/** Extracts ZYX Euler angles in degrees from a column-major 4x4 MediaPipe pose matrix. */
export function matrixToEulerDeg(m: Float32Array | number[]): {
  yaw: number;
  pitch: number;
  roll: number;
} {
  const m00 = m[0];
  const m10 = m[1];
  const m20 = m[2];
  const cosYaw = Math.hypot(m00, m10);
  const yawRad = Math.atan2(-m20, cosYaw);

  const pitchRad = cosYaw < 1e-6 ? Math.atan2(-m[9], m[5]) : Math.atan2(m[6], m[10]);
  const rollRad = cosYaw < 1e-6 ? 0 : Math.atan2(m10, m00);

  return {
    yaw: yawRad * RAD_TO_DEG,
    pitch: pitchRad * RAD_TO_DEG,
    roll: rollRad * RAD_TO_DEG,
  };
}

/** What a pose matrix really tells: a part that is not finite, or a depth of 0, is left out. */
function readMatrixPose(m: Float32Array | number[]): {
  yaw?: number;
  pitch?: number;
  roll?: number;
  x?: number;
  y?: number;
  z?: number;
} {
  const angles = matrixToEulerDeg(m);
  return {
    yaw: finiteOrUndefined(angles.yaw),
    pitch: finiteOrUndefined(angles.pitch),
    roll: finiteOrUndefined(angles.roll),
    x: finiteOrUndefined(m[12]),
    y: finiteOrUndefined(m[13]),
    z: finiteOrUndefined(m[14]) || undefined,
  };
}

export interface WebcamHeadAngles {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

/** Maps calibrated MediaPipe Euler angles (degrees) to Live2D head angles [-30, 30]. */
export function mapWebcamHeadAngles(
  raw: { yaw: number; pitch: number; roll: number },
  calibration: { yaw: number; pitch: number; roll: number },
  headSensitivity: number,
  mirror: boolean
): WebcamHeadAngles {
  const dYaw = wrapAngleDeltaDeg(raw.yaw - calibration.yaw);
  const dPitch = wrapAngleDeltaDeg(raw.pitch - calibration.pitch);
  const dRoll = wrapAngleDeltaDeg(raw.roll - calibration.roll);
  const yawSign = mirror ? -1 : 1;
  const rollSign = mirror ? 1 : -1;

  return {
    yawDeg: clamp(
      dYaw * WEBCAM_HEAD_SPEC.yawGain * headSensitivity * yawSign,
      -WEBCAM_HEAD_SPEC.maxDeg,
      WEBCAM_HEAD_SPEC.maxDeg
    ),
    pitchDeg: clamp(
      -dPitch * WEBCAM_HEAD_SPEC.pitchGain * headSensitivity,
      -WEBCAM_HEAD_SPEC.maxDeg,
      WEBCAM_HEAD_SPEC.maxDeg
    ),
    rollDeg: clamp(
      dRoll * WEBCAM_HEAD_SPEC.rollGain * headSensitivity * rollSign,
      -WEBCAM_HEAD_SPEC.maxDeg,
      WEBCAM_HEAD_SPEC.maxDeg
    ),
  };
}

export interface WebcamBodyPosition {
  posX: number;
  posY: number;
  posZ: number;
}

/**
 * Projects calibrated MediaPipe 3D translation onto normalized 6DoF body axes
 * using perspective-normalized X/Y deltas, log-distance depth, and yaw-coupled Z damping.
 */
export function mapWebcamBodyPosition(
  raw: { x: number; y: number; z: number },
  calibration: { posX?: number; posY?: number; posZ?: number },
  headSensitivity: number,
  mirror: boolean,
  headYawDeg = 0
): WebcamBodyPosition {
  const originX =
    typeof calibration.posX === 'number' && Number.isFinite(calibration.posX)
      ? calibration.posX
      : 0;
  const originY =
    typeof calibration.posY === 'number' && Number.isFinite(calibration.posY)
      ? calibration.posY
      : 0;
  const originZ =
    typeof calibration.posZ === 'number' &&
    Number.isFinite(calibration.posZ) &&
    calibration.posZ !== 0
      ? calibration.posZ
      : DEFAULT_WEBCAM_DEPTH_Z;
  const baseDist = Math.max(WEBCAM_BODY_SPEC.minBaselineDist, Math.abs(originZ));

  const curX = Number.isFinite(raw.x) ? raw.x : originX;
  const curY = Number.isFinite(raw.y) ? raw.y : originY;
  const curDist =
    Number.isFinite(raw.z) && raw.z !== 0
      ? Math.max(WEBCAM_BODY_SPEC.minCurrentDist, Math.abs(raw.z))
      : baseDist;

  const sens = Number.isFinite(headSensitivity)
    ? clamp(headSensitivity, WEBCAM_BODY_SPEC.sensMin, WEBCAM_BODY_SPEC.sensMax)
    : 1;
  const gain = WEBCAM_BODY_SPEC.sensBase + WEBCAM_BODY_SPEC.sensSlope * sens;
  const xSign = mirror ? -1 : 1;

  const normX = ((curX - originX) / baseDist) * xSign;
  const normY = (curY - originY) / baseDist;
  const logDepth = Math.log(baseDist / curDist);

  const yawMag = Number.isFinite(headYawDeg) ? Math.abs(headYawDeg) : 0;
  const yawExcess = Math.max(0, yawMag - WEBCAM_BODY_SPEC.yawDampStartDeg);
  const depthAtten =
    1 -
    Math.min(
      WEBCAM_BODY_SPEC.yawDampMax,
      (yawExcess / WEBCAM_BODY_SPEC.yawDampSpanDeg) * WEBCAM_BODY_SPEC.yawDampMax
    );

  return {
    posX: projectWebcamAxis(normX, WEBCAM_BODY_SPEC.deadzoneXY, WEBCAM_BODY_SPEC.spanX, gain),
    posY: projectWebcamAxis(normY, WEBCAM_BODY_SPEC.deadzoneXY, WEBCAM_BODY_SPEC.spanY, gain),
    posZ: projectWebcamAxis(
      logDepth,
      WEBCAM_BODY_SPEC.deadzoneZ,
      WEBCAM_BODY_SPEC.spanZ,
      gain * depthAtten
    ),
  };
}

function webcamChannelFilterScale(key: ParamId): readonly [number, number] {
  if (key === 'ParamMouthPress' || key === 'ParamMouthShrug') return [0.78, 0.72];
  if (key === 'ParamMouthUpperUp' || key === 'ParamMouthLowerDown') return [1.35, 1.4];
  if (key.includes('Eye') || key.includes('Mouth')) return [1.65, 1.8];
  if (key.startsWith('ParamBodyPos')) return [0.65, 0.6];
  return [1, 1];
}

/**
 * Commercial VBridger-style ARKit 52 Blendshape Tracker powered by MediaPipe + One-Euro Filters.
 */
export class WebcamFaceTracker {
  public readonly wasmPath: string;
  public readonly modelAssetPath: string;
  private landmarker: FaceLandmarker | null = null;
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private running = false;
  private sessionSeq = 0;
  private lastVideoTime = -1;
  private discardedThrough = -1;
  private videoFrameSeq = 0;
  private lastVideoFrameSeq = -1;
  private discardedFrameSeq = -1;
  private videoFrameVideo: HTMLVideoElement | null = null;
  private videoFrameCallbackId: number | null = null;
  private visibilityDoc: Document | null = null;
  private trackEndedCleanups: Array<() => void> = [];
  private pendingCalibration: {
    mode: 'rvfc' | 'time';
    after: number;
    confirm: (telemetry: TrackingTelemetry) => void;
  } | null = null;
  private lastDetectTimestampMs = -1;
  private lastStepMs = performance.now();
  private frameCounter = 0;
  private fpsTimestamp = performance.now();
  private currentFps = 0;
  private lastTelemetry: TrackingTelemetry | null = null;

  private calibration: CalibrationOffsets = { yaw: 0, pitch: 0, roll: 0, mouthOpen: 0 };
  private lastRawPose: {
    yaw: number;
    pitch: number;
    roll: number;
    mouthOpen: number;
    posX: number;
    posY: number;
    posZ?: number;
    gazeX: number;
    gazeY: number;
    blinkL: number;
    blinkR: number;
  } = {
    yaw: 0,
    pitch: 0,
    roll: 0,
    mouthOpen: 0,
    posX: 0,
    posY: 0,
    posZ: undefined,
    gazeX: 0,
    gazeY: 0,
    blinkL: 0,
    blinkR: 0,
  };
  private filters = new Map<ParamId, OneEuroFilter>();
  private smoothed: Partial<ParamValues> = {};
  private latestLandmarks: Array<{ x: number; y: number; z: number }> = [];
  private hasPoseSample = false;
  private posZAutoSeeded = false;
  private readonly getUserMediaImpl?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;

  constructor(options?: WebcamFaceTrackerOptions) {
    this.wasmPath = options?.wasmPath || WASM_LOCAL;
    this.modelAssetPath = options?.modelAssetPath || MODEL_LOCAL;
    this.getUserMediaImpl = options?.getUserMedia;
  }

  private async initLandmarker(session: number): Promise<void> {
    if (this.landmarker) return;
    const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
    if (session !== this.sessionSeq) return;
    const fileset = await FilesetResolver.forVisionTasks(this.wasmPath);
    if (session !== this.sessionSeq) return;

    const createLandmarker = (delegate: 'GPU' | 'CPU') =>
      FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: this.modelAssetPath, delegate },
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
        runningMode: 'VIDEO',
        numFaces: 1,
      });

    let landmarker: FaceLandmarker;
    try {
      landmarker = await createLandmarker('GPU');
    } catch {
      if (session !== this.sessionSeq) return;
      landmarker = await createLandmarker('CPU');
    }
    if (session !== this.sessionSeq) {
      landmarker.close();
      return;
    }
    this.landmarker = landmarker;
  }

  public async start(
    videoEl: HTMLVideoElement,
    unsupportedMessage = 'Camera access is unavailable.',
    onEnded?: () => void
  ): Promise<void> {
    this.stop();
    const session = this.sessionSeq;
    const state = getFaceTrackerRuntimeState(this);
    this.video = videoEl;

    try {
      const requestUserMedia =
        this.getUserMediaImpl ??
        (navigator.mediaDevices?.getUserMedia
          ? (constraints: MediaStreamConstraints) =>
              navigator.mediaDevices.getUserMedia(constraints)
          : null);
      if (!requestUserMedia) {
        throw new Error(unsupportedMessage);
      }

      const cameraPromise = requestUserMedia({
        // Always open at 30: a 60 FPS preference here could pick another device, such as a virtual
        // camera. The rate is raised below, on the camera that was chosen.
        video: createCameraConstraints(30),
        audio: false,
      }).then(async (stream) => {
        if (session !== this.sessionSeq) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        this.stream = stream;
        const videoTracks = stream.getVideoTracks();
        for (const track of videoTracks) {
          if (typeof track.addEventListener !== 'function') continue;
          const handleEnded = () => {
            if (this.sessionSeq !== session) return;
            this.stop();
            onEnded?.();
          };
          track.addEventListener('ended', handleEnded, { once: true });
          if (typeof track.removeEventListener === 'function') {
            this.trackEndedCleanups.push(() => track.removeEventListener('ended', handleEnded));
          }
        }
        if (videoTracks.some((track) => track.readyState === 'ended')) {
          this.stop();
          onEnded?.();
          return;
        }
        state.requestedCaptureFps = 30;
        await this.attachVideo(this.video ?? videoEl);
        if (session === this.sessionSeq) void this.applyCaptureFps();
      });

      const landmarkerPromise = this.initLandmarker(session);
      await Promise.all([cameraPromise, landmarkerPromise]);
      if (session !== this.sessionSeq) return;

      this.running = true;
      this.lastStepMs = performance.now();
      this.fpsTimestamp = this.lastStepMs;
      this.frameCounter = 0;
      this.currentFps = 0;
    } catch (err) {
      if (session !== this.sessionSeq) return;
      this.stop();
      throw err;
    }
  }

  /**
   * Sets the frame rate cap for the camera, now if it is running and otherwise on `start()`. `30` captures at 30 FPS; `60` and `0` (unlimited) capture at 60 FPS where the camera
   * supports it. Never rejects: a camera that refuses the change keeps its current mode.
   */
  public async setCaptureFpsLimit(limit: WebcamFpsLimit): Promise<void> {
    getFaceTrackerRuntimeState(this).captureFpsLimit = normalizeWebcamFpsLimit(limit);
    await this.applyCaptureFps();
  }

  private async applyCaptureFps(): Promise<void> {
    const state = getFaceTrackerRuntimeState(this);
    const stream = this.stream;
    if (!stream) return;
    if (state.applyingCaptureFpsPromise && state.applyingCaptureFpsStream === stream) {
      await state.applyingCaptureFpsPromise;
      return;
    }

    const token = ++state.applyFpsToken;
    let done = false;
    const run = (async () => {
      try {
        while (this.stream === stream) {
          const captureFps = captureFpsFor(state.captureFpsLimit);
          if (state.requestedCaptureFps === captureFps) return;
          const track = stream.getVideoTracks()[0];
          if (!track || typeof track.applyConstraints !== 'function') return;
          state.requestedCaptureFps = captureFps;
          let failed = false;
          try {
            await track.applyConstraints(createCameraConstraints(captureFps));
          } catch {
            failed = true;
            // Forget the request so that choosing the cap again retries it.
            if (this.stream === stream && state.requestedCaptureFps === captureFps) {
              state.requestedCaptureFps = null;
            }
          }
          if (this.stream !== stream) return;
          resetCameraFps(state);
          // Exit on failure unless a newer cap arrived mid-flight; converge to the latest target.
          if (failed && captureFpsFor(state.captureFpsLimit) === captureFps) return;
        }
      } finally {
        done = true;
        if (state.applyFpsToken === token) {
          state.applyingCaptureFpsPromise = null;
          state.applyingCaptureFpsStream = null;
        }
      }
    })();
    if (!done && state.applyFpsToken === token) {
      state.applyingCaptureFpsStream = stream;
      state.applyingCaptureFpsPromise = run;
    }
    await run;
  }

  /** Measured input rate, or the rate the track reports until the first measurement is in. */
  private readCameraFps(): number | undefined {
    const { cameraFps, lastCameraFrameAt } = getFaceTrackerRuntimeState(this);
    if (lastCameraFrameAt >= 0 && performance.now() - lastCameraFrameAt > 2000) return 0;
    if (cameraFps > 0) return cameraFps;
    const reported = this.stream?.getVideoTracks?.()[0]?.getSettings?.().frameRate;
    return reported && Number.isFinite(reported) ? Math.round(reported) : undefined;
  }

  /**
   * Moves the position baseline to a new framing. Another camera mode can crop the picture
   * differently, which changes the estimated distance although the user did not move.
   */
  private rebasePosition(raw: { x: number; y: number; z: number }): void {
    const cal = this.calibration;
    const last = this.lastRawPose;
    if (!cal.posZ) return;
    const oldDist = Math.abs(cal.posZ);
    // Without a pose from the old framing, take the current position as neutral.
    const known = Boolean(last.posZ);
    cal.posZ = known ? (raw.z * cal.posZ) / (last.posZ as number) : raw.z;
    const scale = known ? Math.abs(cal.posZ) / oldDist : 0;
    if (cal.posX !== undefined) cal.posX = raw.x - (last.posX - cal.posX) * scale;
    if (cal.posY !== undefined) cal.posY = raw.y - (last.posY - cal.posY) * scale;
  }

  public async attachVideo(videoEl: HTMLVideoElement): Promise<void> {
    const state = getFaceTrackerRuntimeState(this);
    const attachSeq = ++state.attachSeq;
    if (this.video !== videoEl) {
      if (this.video) {
        this.clearVideoFrameWatcher();
        this.detachVisibilityListener();
        this.video.srcObject = null;
      }
      this.video = videoEl;
      this.pendingCalibration = null;
      this.resetVideoFrameDedupe();
    }

    const stream = this.stream;
    if (!stream) return;
    if (videoEl.srcObject === stream) {
      this.attachVisibilityListener(videoEl);
      if (this.videoFrameVideo !== videoEl) this.startVideoFrameWatcher(videoEl);
      return;
    }
    this.clearVideoFrameWatcher();
    this.pendingCalibration = null;
    this.resetVideoFrameDedupe();
    videoEl.srcObject = stream;
    this.attachVisibilityListener(videoEl);
    try {
      await videoEl.play();
    } catch (err) {
      // Detaching a video during a stop or layout switch can interrupt play().
      if (attachSeq === state.attachSeq && this.video === videoEl && this.stream === stream) {
        throw err;
      }
    }
    if (attachSeq === state.attachSeq && this.video === videoEl && this.stream === stream) {
      this.startVideoFrameWatcher(videoEl);
    }
  }

  /** Forgets the detection. Filters and calibration stay: a face that comes back carries on from them. */
  private clearPose(): void {
    this.latestLandmarks = [];
    this.lastTelemetry = null;
    this.smoothed = {};
    const state = getFaceTrackerRuntimeState(this);
    state.shown = {};
    state.blendFrom = {};
    state.blendStartMs = 0;
    state.blendMs = 0;
    state.detectionGapMs = 0;
  }

  private clearFrameHistory(): void {
    this.clearPose();
    this.filters.clear();
    this.hasPoseSample = false;
    this.frameCounter = 0;
    this.currentFps = 0;
  }

  /**
   * Discards cached pose, telemetry, and filter state, waiting for a fresher video frame before
   * emitting again. Safe to call even while camera startup is still in progress.
   */
  public discardCachedFrame(): void {
    if (!this.video) return;
    if (this.videoFrameVideo === this.video) {
      this.discardedFrameSeq = Math.max(this.lastVideoFrameSeq, this.videoFrameSeq);
      this.discardedThrough = -1;
    } else {
      const time = this.video.currentTime;
      this.discardedThrough = Math.max(this.lastVideoTime, Number.isFinite(time) ? time : -1);
      this.discardedFrameSeq = -1;
    }
    this.clearFrameHistory();
  }

  /**
   * Calibrates neutral pose on the next fresh video frame carrying a valid finite 4x4 facial
   * transformation matrix, superseding any earlier pending calibration request.
   */
  public calibrateOnNextPose(confirm: (telemetry: TrackingTelemetry) => void): void {
    if (!this.running || !this.video) return;
    if (this.videoFrameVideo === this.video) {
      this.pendingCalibration = {
        mode: 'rvfc',
        after: Math.max(this.lastVideoFrameSeq, this.videoFrameSeq),
        confirm,
      };
    } else {
      const time = this.video.currentTime;
      this.pendingCalibration = {
        mode: 'time',
        after: Math.max(this.lastVideoTime, Number.isFinite(time) ? time : -1),
        confirm,
      };
    }
  }

  public stop(): void {
    this.sessionSeq++;
    const state = getFaceTrackerRuntimeState(this);
    state.attachSeq += 1;
    state.requestedCaptureFps = null;
    state.applyFpsToken += 1;
    state.applyingCaptureFpsStream = null;
    state.applyingCaptureFpsPromise = null;
    state.poseAspect = 0;
    state.lastCallMs = 0;
    this.running = false;
    this.pendingCalibration = null;
    this.clearVideoFrameWatcher();
    this.detachVisibilityListener();
    this.resetVideoFrameDedupe();
    this.clearFrameHistory();
    this.lastRawPose.posZ = undefined;
    if (this.posZAutoSeeded) {
      // The user may sit elsewhere next time; a depth they calibrated themselves stays.
      this.calibration.posZ = undefined;
      this.posZAutoSeeded = false;
    }
    for (const cleanup of this.trackEndedCleanups) cleanup();
    this.trackEndedCleanups = [];
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
      this.video = null;
    }
  }

  /**
   * Stops active tracking, detaches listeners, and releases the MediaPipe `FaceLandmarker`.
   */
  public dispose(): void {
    this.stop();
    this.lastDetectTimestampMs = -1;
    if (this.landmarker) {
      try {
        this.landmarker.close();
      } catch {
        // Ignore close failures on already-released MediaPipe instances.
      }
      this.landmarker = null;
    }
  }

  private readonly handleVisibilityChange = (): void => {
    const video = this.video;
    const doc = this.visibilityDoc ?? video?.ownerDocument;
    if (!video || !this.stream || doc?.hidden) return;
    if (!video.paused) return;
    void Promise.resolve(video.play()).catch(() => {
      // Transient foreground resume failures are non-fatal; next user gesture or tick can retry.
    });
  };

  private attachVisibilityListener(video: HTMLVideoElement): void {
    const doc = video.ownerDocument ?? (typeof document !== 'undefined' ? document : null);
    if (this.visibilityDoc === doc) return;
    this.detachVisibilityListener();
    if (doc && typeof doc.addEventListener === 'function') {
      doc.addEventListener('visibilitychange', this.handleVisibilityChange);
      this.visibilityDoc = doc;
    }
  }

  private detachVisibilityListener(): void {
    if (this.visibilityDoc && typeof this.visibilityDoc.removeEventListener === 'function') {
      this.visibilityDoc.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }
    this.visibilityDoc = null;
  }

  private clearVideoFrameWatcher(): void {
    getFaceTrackerRuntimeState(this).rvfcToken += 1;
    const video = this.videoFrameVideo;
    if (
      video &&
      this.videoFrameCallbackId !== null &&
      typeof video.cancelVideoFrameCallback === 'function'
    ) {
      try {
        video.cancelVideoFrameCallback(this.videoFrameCallbackId);
      } catch {
        // Ignore cancellation failures on already-detached video elements.
      }
    }
    this.videoFrameVideo = null;
    this.videoFrameCallbackId = null;
  }

  private resetVideoFrameDedupe(): void {
    resetCameraFps(getFaceTrackerRuntimeState(this));
    this.lastVideoTime = -1;
    this.discardedThrough = -1;
    this.videoFrameSeq = 0;
    this.lastVideoFrameSeq = -1;
    this.discardedFrameSeq = -1;
  }

  private startVideoFrameWatcher(video: HTMLVideoElement): void {
    this.clearVideoFrameWatcher();
    if (typeof video.requestVideoFrameCallback !== 'function') return;
    const state = getFaceTrackerRuntimeState(this);
    const tok = ++state.rvfcToken;
    const onFrame = (now?: number, metadata?: VideoFrameCallbackMetadata) => {
      if (tok !== state.rvfcToken || this.videoFrameVideo !== video) return;
      this.videoFrameSeq += 1;
      // presentedFrames also counts frames whose callback a busy main thread missed.
      measureCameraFps(
        state,
        now ?? performance.now(),
        metadata?.presentedFrames ?? this.videoFrameSeq
      );
      try {
        this.videoFrameCallbackId = video.requestVideoFrameCallback(onFrame);
      } catch {
        if (tok === state.rvfcToken) {
          this.videoFrameVideo = null;
          this.videoFrameCallbackId = null;
        }
      }
    };
    this.videoFrameVideo = video;
    try {
      this.videoFrameCallbackId = video.requestVideoFrameCallback(onFrame);
    } catch {
      if (tok === state.rvfcToken) {
        this.videoFrameVideo = null;
        this.videoFrameCallbackId = null;
      }
    }
  }

  public calibrateNeutral(): void {
    if (!this.hasPoseSample) return;
    this.calibration = { ...this.lastRawPose };
    if (this.calibration.posZ !== undefined) this.posZAutoSeeded = false;
  }

  public getLandmarks(): Array<{ x: number; y: number; z: number }> {
    return this.latestLandmarks;
  }

  public isRunning(): boolean {
    return this.running;
  }

  /**
   * Call once per drawn frame. Detections arrive at the camera rate, so between two of them the
   * parameters move toward the newest one instead of holding still and then jumping.
   */
  public step(
    config: FaceTrackingConfig,
    options?: { petEyeCompensation?: boolean }
  ): { params: Partial<ParamValues> | null; telemetry: TrackingTelemetry } {
    const discardedByCount = this.discardedFrameSeq >= 0;
    if (discardedByCount || this.discardedThrough >= 0) {
      const video = this.video;
      if (!this.running || !video || !isVideoFrameReady(video)) return idleResult(false, 0);
      // The frame watcher can start or fail after the frame was discarded; then the picture that
      // was looked at last stands in for the discarded one.
      const [shown, seen] =
        this.videoFrameVideo === video
          ? [
              this.videoFrameSeq,
              discardedByCount ? this.discardedFrameSeq : Math.max(0, this.lastVideoFrameSeq),
            ]
          : [video.currentTime, discardedByCount ? this.lastVideoTime : this.discardedThrough];
      if (!Number.isFinite(shown) || shown <= seen) return idleResult(false, 0);

      this.discardedFrameSeq = -1;
      this.discardedThrough = -1;
      // The wait must not lower the measured detection rate.
      this.fpsTimestamp = performance.now();
    }

    if (!this.running || !this.video || !this.landmarker || !isVideoFrameReady(this.video)) {
      // The next ready picture counts as new even at the same video time.
      this.lastVideoTime = -1;
      this.lastVideoFrameSeq = -1;
      this.clearPose();
      return idleResult(this.running, this.running ? this.currentFps : 0);
    }

    const now = performance.now();
    const blend = getFaceTrackerRuntimeState(this);
    const previousCallMs = blend.lastCallMs;
    blend.lastCallMs = now;
    const usesVideoFrameWatcher = this.videoFrameVideo === this.video;
    const hasNewVideoFrame = usesVideoFrameWatcher
      ? this.videoFrameSeq !== this.lastVideoFrameSeq
      : this.video.currentTime !== this.lastVideoTime;
    if (!hasNewVideoFrame) {
      if (!this.lastTelemetry || this.latestLandmarks.length === 0)
        return idleResult(true, this.currentFps, this.readCameraFps());
      return {
        params: Object.keys(this.smoothed).length ? stepBlend(blend, this.smoothed, now) : null,
        telemetry: {
          ...this.lastTelemetry,
          fps: this.currentFps,
          cameraFps: this.readCameraFps(),
        },
      };
    }

    const dt = Math.min(Math.max((now - this.lastStepMs) / 1000, 0.004), 0.1);
    startBlend(blend, this.lastStepMs, previousCallMs, now);
    this.lastStepMs = now;
    this.lastVideoTime = this.video.currentTime;
    this.lastVideoFrameSeq = this.videoFrameSeq;

    // Stored before the call: a timestamp is used up even when the detection fails.
    const timestamp = computeMonotonicVideoTimestampMs(now, this.lastDetectTimestampMs);
    this.lastDetectTimestampMs = timestamp;
    let result: Partial<FaceLandmarkerResult> | undefined;
    try {
      result = this.landmarker.detectForVideo(this.video, timestamp);
    } catch {
      // Short GPU trouble; the next picture tries again.
      this.clearPose();
      return idleResult(true, this.currentFps, this.readCameraFps());
    }

    this.frameCounter++;
    if (now - this.fpsTimestamp >= 1000) {
      this.currentFps = Math.round((this.frameCounter * 1000) / (now - this.fpsTimestamp));
      this.frameCounter = 0;
      this.fpsTimestamp = now;
    }

    const landmarks = result?.faceLandmarks?.[0];
    if (!result || !landmarks?.length) {
      this.clearPose();
      return idleResult(true, this.currentFps, this.readCameraFps());
    }
    this.latestLandmarks = landmarks;

    const bs: Record<string, number> = {};
    if (result.faceBlendshapes && result.faceBlendshapes[0]) {
      for (const cat of result.faceBlendshapes[0].categories) {
        bs[cat.categoryName] = cat.score;
      }
    }

    // Whatever the matrix does not tell stays neutral.
    const matrix = result.facialTransformationMatrixes?.[0]?.data;
    const seen = matrix && matrix.length >= 16 ? readMatrixPose(matrix) : undefined;
    const rawYaw = seen?.yaw ?? 0;
    const rawPitch = seen?.pitch ?? 0;
    const rawRoll = seen?.roll ?? 0;
    const rawPosX = seen?.x ?? this.calibration.posX ?? 0;
    const rawPosY = seen?.y ?? this.calibration.posY ?? 0;
    const rawPosZ = seen?.z ?? this.calibration.posZ;

    if (seen?.z !== undefined) {
      const state = getFaceTrackerRuntimeState(this);
      const aspect = this.video.videoWidth / this.video.videoHeight;
      if (state.poseAspect > 0 && Math.abs(aspect / state.poseAspect - 1) > 0.02) {
        this.rebasePosition({ x: rawPosX, y: rawPosY, z: seen.z });
      }
      state.poseAspect = aspect;

      // The first distance seen counts as neutral, or the body would jump to it.
      if (this.calibration.posZ === undefined) {
        this.calibration.posZ = seen.z;
        this.posZAutoSeeded = true;
      }
    }

    const rawJaw = bs.jawOpen ?? 0;

    const headSens = config.headSensitivity;
    const eyeSens = config.eyeSensitivity;
    const mouthSens = config.mouthSensitivity;

    // Eyes & Gaze (optional pet-mode downward-gaze anti-squint & centering compensation)
    const blinkL = bs.eyeBlinkLeft ?? 0;
    const blinkR = bs.eyeBlinkRight ?? 0;
    const wideL = bs.eyeWideLeft ?? 0;
    const wideR = bs.eyeWideRight ?? 0;
    const lookOutL = bs.eyeLookOutLeft ?? 0;
    const lookInL = bs.eyeLookInLeft ?? 0;
    const lookOutR = bs.eyeLookOutRight ?? 0;
    const lookInR = bs.eyeLookInRight ?? 0;
    const lookUp = ((bs.eyeLookUpLeft ?? 0) + (bs.eyeLookUpRight ?? 0)) * 0.5;
    const lookDownL = bs.eyeLookDownLeft ?? 0;
    const lookDownR = bs.eyeLookDownRight ?? 0;
    const lookDown = (lookDownL + lookDownR) * 0.5;

    const eyeInput = {
      blinkL,
      blinkR,
      wideL,
      wideR,
      lookOutL,
      lookInL,
      lookOutR,
      lookInR,
      lookUp,
      lookDown,
      lookDownL,
      lookDownR,
      eyeSensitivity: eyeSens,
      mirror: config.mirror,
      petMode: Boolean(options?.petEyeCompensation),
      calibrationGazeX: this.calibration.gazeX,
      calibrationGazeY: this.calibration.gazeY,
      calibrationBlinkL: this.calibration.blinkL,
      calibrationBlinkR: this.calibration.blinkR,
    };
    let eyeGaze = computeEyeAndGazeParams(eyeInput);

    this.lastRawPose = {
      yaw: rawYaw,
      pitch: rawPitch,
      roll: rawRoll,
      mouthOpen: rawJaw,
      posX: rawPosX,
      posY: rawPosY,
      posZ: rawPosZ,
      gazeX: eyeGaze.rawGazeX,
      gazeY: eyeGaze.rawGazeY,
      blinkL,
      blinkR,
    };
    this.hasPoseSample = true;

    // Apply the baseline before mapping this frame, including the cached result
    // returned if the camera stalls again immediately after calibration.
    const pending = this.pendingCalibration;
    const isFreshForCalibration =
      pending !== null &&
      (pending.mode === 'rvfc'
        ? usesVideoFrameWatcher && this.lastVideoFrameSeq > pending.after
        : this.lastVideoTime > pending.after);
    let confirmCalibration: ((telemetry: TrackingTelemetry) => void) | null = null;
    if (pending && isFreshForCalibration && isValidPoseMatrix(matrix)) {
      this.pendingCalibration = null;
      confirmCalibration = pending.confirm;
      this.calibrateNeutral();
      this.filters.clear();
      blend.blendFrom = {};
      eyeGaze = computeEyeAndGazeParams({
        ...eyeInput,
        calibrationGazeX: eyeGaze.rawGazeX,
        calibrationGazeY: eyeGaze.rawGazeY,
        calibrationBlinkL: blinkL,
        calibrationBlinkR: blinkR,
      });
    }

    const head = mapWebcamHeadAngles(
      { yaw: rawYaw, pitch: rawPitch, roll: rawRoll },
      this.calibration,
      headSens,
      config.mirror
    );
    const body = mapWebcamBodyPosition(
      { x: rawPosX, y: rawPosY, z: rawPosZ ?? DEFAULT_WEBCAM_DEPTH_Z },
      this.calibration,
      headSens,
      config.mirror,
      head.yawDeg
    );

    const innerUp = bs.browInnerUp ?? 0;
    const outerUpL = bs.browOuterUpLeft ?? 0;
    const outerUpR = bs.browOuterUpRight ?? 0;
    const downL = bs.browDownLeft ?? 0;
    const downR = bs.browDownRight ?? 0;
    const browYL = clamp((outerUpL * 0.72 + innerUp * 0.52 - downL * 1.15) * 1.28, -1, 1);
    const browYR = clamp((outerUpR * 0.72 + innerUp * 0.52 - downR * 1.15) * 1.28, -1, 1);
    const browAngleL = clamp((innerUp - downL) * 0.95, -1, 1);
    const browAngleR = clamp((innerUp - downR) * 0.95, -1, 1);
    const browFormL = clamp((outerUpL + innerUp * 0.5 - downL) * 0.85, -1, 1);
    const browFormR = clamp((outerUpR + innerUp * 0.5 - downR) * 0.85, -1, 1);

    const mouth = computeArkitMouthCheekParams({
      profile: 'webcam',
      blendShapes: bs,
      calibratedJawOpen: this.calibration.mouthOpen,
      mouthSensitivity: mouthSens,
      mirror: config.mirror,
    });
    const fine = fineMouthFromTracking(bs, 'webcam', mouthSens, config.mirror ? 1 : -1);

    const rawTargets: Partial<ParamValues> = {
      ParamAngleX: head.yawDeg,
      ParamAngleY: head.pitchDeg,
      ParamAngleZ: head.rollDeg,
      ParamBodyAngleX: clamp(head.yawDeg * 0.36, -15, 15),
      ParamBodyAngleY: clamp(head.pitchDeg * 0.22, -10, 10),
      ParamBodyAngleZ: clamp(head.rollDeg * 0.4, -12, 12),
      ParamBodyPosX: body.posX,
      ParamBodyPosY: body.posY,
      ParamBodyPosZ: body.posZ,
      ParamEyeLOpen: eyeGaze.eyeLOpen,
      ParamEyeROpen: eyeGaze.eyeROpen,
      ParamEyeLSmile: mouth.eyeLSmile,
      ParamEyeRSmile: mouth.eyeRSmile,
      ParamEyeBallX: eyeGaze.gazeX,
      ParamEyeBallY: eyeGaze.gazeY,
      ParamBrowLY: config.mirror ? browYR : browYL,
      ParamBrowRY: config.mirror ? browYL : browYR,
      ParamBrowLAngle: config.mirror ? browAngleR : browAngleL,
      ParamBrowRAngle: config.mirror ? browAngleL : browAngleR,
      ParamBrowLForm: config.mirror ? browFormR : browFormL,
      ParamBrowRForm: config.mirror ? browFormL : browFormR,
      ParamMouthOpenY: mouth.mouthOpenY,
      ParamMouthForm: mouth.mouthForm,
      ParamMouthFunnel: mouth.mouthFunnel,
      ParamMouthPucker: mouth.mouthPucker,
      ParamMouthX: clamp(mouth.mouthX + fine.mouthSkewX, -1, 1),
      ParamCheekPuff: mouth.cheekPuff,
      ParamCheek: mouth.cheek,
      ParamMouthPress: fine.mouthPress,
      ParamMouthShrug: fine.mouthShrug,
      ParamMouthUpperUp: fine.mouthUpperUp,
      ParamMouthLowerDown: fine.mouthLowerDown,
      ParamNoseSneer: fine.noseSneer,
    };

    const smoothAmt = clamp(Number.isFinite(config.smoothing) ? config.smoothing : 0.35, 0, 1);
    const cutoffBase = 0.65 + (1 - smoothAmt) * 3.8;
    const betaBase = 0.02 + (1 - smoothAmt) * 0.14;

    for (const paramKey of Object.keys(rawTargets) as ParamId[]) {
      const [cutoffMult, betaMult] = webcamChannelFilterScale(paramKey);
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

    const telemetry: TrackingTelemetry = {
      active: true,
      fps: this.currentFps,
      cameraFps: this.readCameraFps(),
      faceDetected: true,
      confidence: 0.97,
      headYaw: head.yawDeg,
      headPitch: head.pitchDeg,
      headRoll: head.rollDeg,
      jawOpen: mouth.mouthOpenY,
      eyeBlinkL: clamp(blinkL, 0, 1),
      eyeBlinkR: clamp(blinkR, 0, 1),
    };
    this.lastTelemetry = telemetry;
    confirmCalibration?.(telemetry);

    return {
      params: stepBlend(blend, this.smoothed, now),
      telemetry,
    };
  }
}
