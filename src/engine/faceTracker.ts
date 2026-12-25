import type { FaceLandmarker } from '@mediapipe/tasks-vision';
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

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo <= 0 && hi >= 0 ? 0 : lo;
  const clamped = Math.max(lo, Math.min(hi, v));
  return clamped === 0 ? 0 : clamped;
}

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

/**
 * Checks whether an HTMLVideoElement has decoded a non-empty frame that can be
 * safely passed to MediaPipe `detectForVideo()`.
 */
export function isVideoFrameReady(
  video: Pick<HTMLVideoElement, 'readyState' | 'videoWidth' | 'videoHeight'> | null | undefined
): boolean {
  if (!video || video.readyState < 2) return false;
  return (
    Number.isFinite(video.videoWidth) &&
    Number.isFinite(video.videoHeight) &&
    video.videoWidth > 0 &&
    video.videoHeight > 0
  );
}

/**
 * Computes a strictly increasing non-negative integer millisecond timestamp for
 * MediaPipe VIDEO-mode `detectForVideo()`, protecting against coarse clocks
 * (Firefox/Safari 1-2ms quantization) and reused landmarker instances across restarts.
 */
export function computeMonotonicVideoTimestampMs(nowMs: number, lastTimestampMs: number): number {
  const raw = Number.isFinite(nowMs) ? Math.floor(nowMs) : 0;
  if (!Number.isFinite(lastTimestampMs) || lastTimestampMs < 0) {
    return Math.max(0, raw);
  }
  return Math.max(raw, Math.floor(lastTimestampMs) + 1);
}

function applyDeadzone(delta: number, dz: number): number {
  if (!Number.isFinite(delta)) return 0;
  const abs = Math.abs(delta);
  if (abs <= dz) return 0;
  return Math.sign(delta) * (abs - dz);
}

function isValidPoseMatrix(matrix: Float32Array | number[] | undefined): boolean {
  if (!matrix || matrix.length < 16) return false;
  for (let i = 0; i < matrix.length; i++) {
    if (!Number.isFinite(matrix[i])) return false;
  }
  return true;
}

/**
 * Extracts column-4 camera-space translation (cm, OpenGL +X image-right, +Y image-up, +Z toward camera)
 * from MediaPipe's 4x4 column-major facial transformation matrix.
 */
export function matrixToTranslation(m: Float32Array | number[]): {
  x: number;
  y: number;
  z: number;
} {
  const valid = m.length >= 16;
  const x = valid && Number.isFinite(m[12]) ? m[12] : 0;
  const y = valid && Number.isFinite(m[13]) ? m[13] : 0;
  const z = valid && Number.isFinite(m[14]) && m[14] !== 0 ? m[14] : DEFAULT_WEBCAM_DEPTH_Z;
  return { x, y, z };
}

/**
 * Extract ZYX Euler angles (in degrees) from MediaPipe's 4x4 column-major
 * facial transformation matrix (+X image-right, +Y image-up, +Z toward camera).
 */
export function matrixToEulerDeg(m: Float32Array | number[]): {
  yaw: number;
  pitch: number;
  roll: number;
} {
  // Column-major 4x4 layout: element (row, col) lives at m[col * 4 + row].
  const r00 = m[0];
  const r10 = m[1];
  const r20 = m[2];
  const r11 = m[5];
  const r21 = m[6];
  const r12 = m[9];
  const r22 = m[10];

  const sy = Math.sqrt(r00 * r00 + r10 * r10);
  const singular = sy < 1e-6;
  let pitch: number;
  let yaw: number;
  let roll: number;

  if (!singular) {
    pitch = Math.atan2(r21, r22);
    yaw = Math.atan2(-r20, sy);
    roll = Math.atan2(r10, r00);
  } else {
    pitch = Math.atan2(-r12, r11);
    yaw = Math.atan2(-r20, sy);
    roll = 0;
  }

  const rad2deg = 180 / Math.PI;
  return { yaw: yaw * rad2deg, pitch: pitch * rad2deg, roll: roll * rad2deg };
}

export interface WebcamHeadAngles {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

/**
 * Maps calibrated MediaPipe Euler angles (deg, unflipped webcam frame, OpenGL +X right / +Y up / +Z out)
 * to Live2D head parameters (+X screen-right, +Y up, +Z clockwise/screen-right tilt).
 */
export function mapWebcamHeadAngles(
  raw: { yaw: number; pitch: number; roll: number },
  calibration: { yaw: number; pitch: number; roll: number },
  headSensitivity: number,
  mirror: boolean
): WebcamHeadAngles {
  // Unflipped raw camera: turning head screen-right yields rawYaw < 0, while tilting head
  // toward right shoulder (top toward image-left / CCW in +Y-up space) yields rawRoll > 0.
  const mirrorSign = mirror ? -1 : 1;
  const screenRightSign = mirror ? 1 : -1;
  return {
    yawDeg: clamp(
      wrapAngleDeltaDeg(raw.yaw - calibration.yaw) * 1.18 * headSensitivity * mirrorSign,
      -30,
      30
    ),
    pitchDeg: clamp(
      -wrapAngleDeltaDeg(raw.pitch - calibration.pitch) * 1.28 * headSensitivity,
      -30,
      30
    ),
    rollDeg: clamp(
      wrapAngleDeltaDeg(raw.roll - calibration.roll) * 1.08 * headSensitivity * screenRightSign,
      -30,
      30
    ),
  };
}

export interface WebcamBodyPosition {
  posX: number;
  posY: number;
  posZ: number;
}

/**
 * Maps calibrated MediaPipe 3D camera-space translation (unflipped webcam frame, OpenGL +X right,
 * +Y up, +Z toward camera with faces at z < 0) into normalized 6DoF body parameters
 * (`ParamBodyPosX`: +1 screen-right, `ParamBodyPosY`: +1 up, `ParamBodyPosZ`: +1 lean forward).
 *
 * Uses perspective-normalized X/Y deltas and symmetric log-distance depth so sensitivity stays
 * consistent regardless of initial seating distance, with yaw damping to suppress PnP Z drift.
 */
export function mapWebcamBodyPosition(
  raw: { x: number; y: number; z: number },
  calibration: { posX?: number; posY?: number; posZ?: number },
  headSensitivity: number,
  mirror: boolean,
  headYawDeg = 0
): WebcamBodyPosition {
  const calX = Number.isFinite(calibration.posX) ? (calibration.posX as number) : 0;
  const calY = Number.isFinite(calibration.posY) ? (calibration.posY as number) : 0;
  const calZRaw =
    Number.isFinite(calibration.posZ) && (calibration.posZ as number) !== 0
      ? (calibration.posZ as number)
      : DEFAULT_WEBCAM_DEPTH_Z;
  const calDist = Math.max(15, Math.abs(calZRaw));

  const rx = Number.isFinite(raw.x) ? raw.x : calX;
  const ry = Number.isFinite(raw.y) ? raw.y : calY;
  const curDist = Number.isFinite(raw.z) && raw.z !== 0 ? Math.max(10, Math.abs(raw.z)) : calDist;

  // Unflipped camera: moving screen-right shifts face toward image-left (rx < calX).
  const mirrorSign = mirror ? -1 : 1;
  const sens = Number.isFinite(headSensitivity) ? clamp(headSensitivity, 0.25, 2.5) : 1;
  const sensGain = 0.55 + 0.45 * sens;

  const relX = ((rx - calX) / calDist) * mirrorSign;
  const relY = (ry - calY) / calDist;
  const relZ = Math.log(calDist / curDist);

  const absYaw = Number.isFinite(headYawDeg) ? Math.abs(headYawDeg) : 0;
  const yawDamp = 1 - Math.min(0.45, Math.max(0, (absYaw - 12) / 18) * 0.45);

  const dx = applyDeadzone(relX, 0.025);
  const dy = applyDeadzone(relY, 0.025);
  const dz = applyDeadzone(relZ, 0.035);

  return {
    posX: clamp(Math.tanh((dx / 0.24) * sensGain), -1, 1),
    posY: clamp(Math.tanh((dy / 0.2) * sensGain), -1, 1),
    posZ: clamp(Math.tanh((dz / 0.3) * sensGain * yawDamp), -1, 1),
  };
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
    if (!stream || videoEl.srcObject === stream) {
      if (stream && videoEl.srcObject === stream) {
        this.attachVisibilityListener(videoEl);
        if (this.videoFrameVideo !== videoEl) {
          this.startVideoFrameWatcher(videoEl);
        }
      }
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

  private clearPose(): void {
    this.smoothed = {};
    const state = getFaceTrackerRuntimeState(this);
    state.shown = {};
    state.blendFrom = {};
    state.blendStartMs = 0;
    state.blendMs = 0;
    state.detectionGapMs = 0;
  }

  private clearFrameHistory(): void {
    this.latestLandmarks = [];
    this.lastTelemetry = null;
    this.filters.clear();
    this.clearPose();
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
    if (this.lastRawPose.posZ !== undefined) {
      this.posZAutoSeeded = false;
    }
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
    if (this.discardedFrameSeq >= 0 || this.discardedThrough >= 0) {
      if (!this.running || !this.video || !isVideoFrameReady(this.video)) {
        return { params: null, telemetry: createIdleTelemetry(false, 0) };
      }
      const usesWatcher = this.videoFrameVideo === this.video;
      if (this.discardedFrameSeq >= 0) {
        if (usesWatcher && this.videoFrameSeq <= this.discardedFrameSeq) {
          return { params: null, telemetry: createIdleTelemetry(false, 0) };
        }
        if (!usesWatcher) {
          const time = this.video.currentTime;
          if (!Number.isFinite(time) || time <= this.lastVideoTime) {
            return { params: null, telemetry: createIdleTelemetry(false, 0) };
          }
        }
      } else if (usesWatcher) {
        if (this.videoFrameSeq <= Math.max(0, this.lastVideoFrameSeq)) {
          return { params: null, telemetry: createIdleTelemetry(false, 0) };
        }
      } else {
        const time = this.video.currentTime;
        if (!Number.isFinite(time) || time <= this.discardedThrough) {
          return { params: null, telemetry: createIdleTelemetry(false, 0) };
        }
      }
      this.discardedFrameSeq = -1;
      this.discardedThrough = -1;
      this.fpsTimestamp = performance.now();
    }

    if (!this.running || !this.video || !this.landmarker || !isVideoFrameReady(this.video)) {
      this.lastVideoTime = -1;
      this.lastVideoFrameSeq = -1;
      this.latestLandmarks = [];
      this.lastTelemetry = null;
      this.clearPose();
      return {
        params: null,
        telemetry: createIdleTelemetry(this.running, this.running ? this.currentFps : 0),
      };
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
      if (this.latestLandmarks.length === 0 || !this.lastTelemetry) {
        return {
          params: null,
          telemetry: createIdleTelemetry(true, this.currentFps, this.readCameraFps()),
        };
      }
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

    const detectTimestampMs = computeMonotonicVideoTimestampMs(now, this.lastDetectTimestampMs);
    this.lastDetectTimestampMs = detectTimestampMs;

    let result: ReturnType<FaceLandmarker['detectForVideo']>;
    try {
      result = this.landmarker.detectForVideo(this.video, detectTimestampMs);
    } catch {
      this.latestLandmarks = [];
      this.lastTelemetry = null;
      this.clearPose();
      return {
        params: null,
        telemetry: createIdleTelemetry(true, this.currentFps, this.readCameraFps()),
      };
    }

    this.frameCounter++;
    if (now - this.fpsTimestamp >= 1000) {
      this.currentFps = Math.round((this.frameCounter * 1000) / (now - this.fpsTimestamp));
      this.frameCounter = 0;
      this.fpsTimestamp = now;
    }

    const hasFace = Boolean(
      Array.isArray(result?.faceLandmarks?.[0]) && result.faceLandmarks[0].length > 0
    );

    if (!hasFace) {
      this.latestLandmarks = [];
      this.lastTelemetry = null;
      this.clearPose();
      return {
        params: null,
        telemetry: createIdleTelemetry(true, this.currentFps, this.readCameraFps()),
      };
    }

    this.latestLandmarks = result.faceLandmarks[0];

    const bs: Record<string, number> = {};
    if (result.faceBlendshapes && result.faceBlendshapes[0]) {
      for (const cat of result.faceBlendshapes[0].categories) {
        bs[cat.categoryName] = cat.score;
      }
    }

    let rawYaw = 0;
    let rawPitch = 0;
    let rawRoll = 0;
    let rawPosX = this.calibration.posX ?? 0;
    let rawPosY = this.calibration.posY ?? 0;
    let rawPosZ: number | undefined = this.calibration.posZ;
    if (result.facialTransformationMatrixes && result.facialTransformationMatrixes[0]) {
      const mat = result.facialTransformationMatrixes[0].data;
      if (mat && mat.length >= 16) {
        const euler = matrixToEulerDeg(mat);
        if (Number.isFinite(euler.yaw)) rawYaw = euler.yaw;
        if (Number.isFinite(euler.pitch)) rawPitch = euler.pitch;
        if (Number.isFinite(euler.roll)) rawRoll = euler.roll;
        const trans = matrixToTranslation(mat);
        if (Number.isFinite(mat[12])) rawPosX = trans.x;
        if (Number.isFinite(mat[13])) rawPosY = trans.y;
        if (Number.isFinite(mat[14]) && mat[14] !== 0) {
          rawPosZ = trans.z;
          const state = getFaceTrackerRuntimeState(this);
          const aspect = this.video.videoWidth / this.video.videoHeight;
          if (state.poseAspect > 0 && Math.abs(aspect / state.poseAspect - 1) > 0.02) {
            this.rebasePosition({ x: rawPosX, y: rawPosY, z: trans.z });
          }
          state.poseAspect = aspect;
          // Auto-baseline initial seating depth on the first valid matrix frame so startup stays neutral at 0.
          if (this.calibration.posZ === undefined) {
            this.calibration.posZ = rawPosZ;
            this.posZAutoSeeded = true;
          }
        }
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
    const matrix = result.facialTransformationMatrixes?.[0]?.data;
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

    const { yawDeg, pitchDeg, rollDeg } = mapWebcamHeadAngles(
      { yaw: rawYaw, pitch: rawPitch, roll: rawRoll },
      this.calibration,
      headSens,
      config.mirror
    );
    const {
      posX: bodyPosX,
      posY: bodyPosY,
      posZ: bodyPosZ,
    } = mapWebcamBodyPosition(
      { x: rawPosX, y: rawPosY, z: rawPosZ ?? DEFAULT_WEBCAM_DEPTH_Z },
      this.calibration,
      headSens,
      config.mirror,
      yawDeg
    );

    const mappedEyeLOpen = eyeGaze.eyeLOpen;
    const mappedEyeROpen = eyeGaze.eyeROpen;
    const gazeX = eyeGaze.gazeX;
    const gazeY = eyeGaze.gazeY;

    // Eyebrows (Y + Angle + Form)
    const browUpInner = bs.browInnerUp ?? 0;
    const browUpL = bs.browOuterUpLeft ?? 0;
    const browUpR = bs.browOuterUpRight ?? 0;
    const browDownL = bs.browDownLeft ?? 0;
    const browDownR = bs.browDownRight ?? 0;
    const rawBrowLY = clamp((browUpL * 0.72 + browUpInner * 0.52 - browDownL * 1.15) * 1.28, -1, 1);
    const rawBrowRY = clamp((browUpR * 0.72 + browUpInner * 0.52 - browDownR * 1.15) * 1.28, -1, 1);
    const rawBrowLAngle = clamp((browUpInner - browDownL) * 0.95, -1, 1);
    const rawBrowRAngle = clamp((browUpInner - browDownR) * 0.95, -1, 1);
    const rawBrowLForm = clamp((browUpL + browUpInner * 0.5 - browDownL) * 0.85, -1, 1);
    const rawBrowRForm = clamp((browUpR + browUpInner * 0.5 - browDownR) * 0.85, -1, 1);

    // Mouth, Jaw, Cheek & Eye-Smile ARKit Channels (parity-aligned with iPhone tracker)
    const mouthCheek = computeArkitMouthCheekParams({
      profile: 'webcam',
      blendShapes: bs,
      calibratedJawOpen: this.calibration.mouthOpen,
      mouthSensitivity: mouthSens,
      mirror: config.mirror,
    });
    const mouthOpenY = mouthCheek.mouthOpenY;
    const fineMouth = fineMouthFromTracking(bs, 'webcam', mouthSens, config.mirror ? 1 : -1);

    const target: Partial<ParamValues> = {
      ParamAngleX: yawDeg,
      ParamAngleY: pitchDeg,
      ParamAngleZ: rollDeg,
      ParamBodyAngleX: clamp(yawDeg * 0.36, -15, 15),
      ParamBodyAngleY: clamp(pitchDeg * 0.22, -10, 10),
      ParamBodyAngleZ: clamp(rollDeg * 0.4, -12, 12),
      ParamBodyPosX: bodyPosX,
      ParamBodyPosY: bodyPosY,
      ParamBodyPosZ: bodyPosZ,
      ParamEyeLOpen: mappedEyeLOpen,
      ParamEyeROpen: mappedEyeROpen,
      ParamEyeLSmile: mouthCheek.eyeLSmile,
      ParamEyeRSmile: mouthCheek.eyeRSmile,
      ParamEyeBallX: gazeX,
      ParamEyeBallY: gazeY,
      ParamBrowLY: config.mirror ? rawBrowRY : rawBrowLY,
      ParamBrowRY: config.mirror ? rawBrowLY : rawBrowRY,
      ParamBrowLAngle: config.mirror ? rawBrowRAngle : rawBrowLAngle,
      ParamBrowRAngle: config.mirror ? rawBrowLAngle : rawBrowRAngle,
      ParamBrowLForm: config.mirror ? rawBrowRForm : rawBrowLForm,
      ParamBrowRForm: config.mirror ? rawBrowLForm : rawBrowRForm,
      ParamMouthOpenY: mouthCheek.mouthOpenY,
      ParamMouthForm: mouthCheek.mouthForm,
      ParamMouthFunnel: mouthCheek.mouthFunnel,
      ParamMouthPucker: mouthCheek.mouthPucker,
      ParamMouthX: clamp(mouthCheek.mouthX + fineMouth.mouthSkewX, -1, 1),
      ParamCheekPuff: mouthCheek.cheekPuff,
      ParamCheek: mouthCheek.cheek,
      ParamMouthPress: fineMouth.mouthPress,
      ParamMouthShrug: fineMouth.mouthShrug,
      ParamMouthUpperUp: fineMouth.mouthUpperUp,
      ParamMouthLowerDown: fineMouth.mouthLowerDown,
      ParamNoseSneer: fineMouth.noseSneer,
    };

    // Per-channel One-Euro Adaptive Low-Pass Filtering
    // Higher config.smoothing -> lower minCutoff (silky steady), lower smoothing -> higher minCutoff (snappy)
    const smoothing = clamp(Number.isFinite(config.smoothing) ? config.smoothing : 0.35, 0, 1);
    const baseMinCutoff = 0.65 + (1 - smoothing) * 3.8;
    const baseBeta = 0.02 + (1 - smoothing) * 0.14;

    for (const key of Object.keys(target) as ParamId[]) {
      const val = target[key]!;
      let f = this.filters.get(key);
      const isPos = key.startsWith('ParamBodyPos');
      // 2D depth-ambiguous lip press/roll/shrug/jawForward need heavier smoothing to avoid jitter.
      const isHeavySmooth = key === 'ParamMouthPress' || key === 'ParamMouthShrug';
      const isModerateMouth = key === 'ParamMouthUpperUp' || key === 'ParamMouthLowerDown';
      const isSnappy =
        !isHeavySmooth && !isModerateMouth && (key.includes('Eye') || key.includes('Mouth'));
      const minC = isHeavySmooth
        ? baseMinCutoff * 0.78
        : isModerateMouth
          ? baseMinCutoff * 1.35
          : isSnappy
            ? baseMinCutoff * 1.65
            : isPos
              ? baseMinCutoff * 0.65
              : baseMinCutoff;
      const beta = isHeavySmooth
        ? baseBeta * 0.72
        : isModerateMouth
          ? baseBeta * 1.4
          : isSnappy
            ? baseBeta * 1.8
            : isPos
              ? baseBeta * 0.6
              : baseBeta;
      if (!f) {
        f = new OneEuroFilter(minC, beta);
        this.filters.set(key, f);
      } else {
        f.setParams(minC, beta);
      }
      this.smoothed[key] = f.filter(val, dt);
    }

    const telemetry: TrackingTelemetry = {
      active: true,
      fps: this.currentFps,
      cameraFps: this.readCameraFps(),
      faceDetected: true,
      confidence: 0.97,
      headYaw: yawDeg,
      headPitch: pitchDeg,
      headRoll: rollDeg,
      jawOpen: mouthOpenY,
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
