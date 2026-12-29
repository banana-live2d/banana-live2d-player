/**
 * Camera, video element and face model for webcam tracker tests, so that they can go through the
 * public `start()`. A test file loads the model part with
 * `vi.mock('@mediapipe/tasks-vision', () => import('./helpers/fakeWebcam.ts'))`.
 */
import { vi } from 'vitest';
import { FakePage, ListeningTarget } from './fakePage.ts';

export interface HeadPose {
  yaw?: number;
  pitch?: number;
  roll?: number;
  at?: readonly [number, number, number];
}

function spin(v: number[], from: number, to: number, degrees: number): void {
  const angle = (degrees * Math.PI) / 180;
  const [a, b] = [v[from], v[to]];
  v[from] = a * Math.cos(angle) - b * Math.sin(angle);
  v[to] = a * Math.sin(angle) + b * Math.cos(angle);
}

/** Column-major 4x4 matrix of a head turned by pitch, then yaw, then roll (degrees). */
export function headMatrix(pose: HeadPose = {}): Float32Array {
  const { yaw = 0, pitch = 0, roll = 0, at = [0, 0, -40] } = pose;
  const matrix = new Float32Array(16);
  for (let axis = 0; axis < 3; axis++) {
    const column = [0, 0, 0];
    column[axis] = 1;
    spin(column, 1, 2, pitch);
    spin(column, 2, 0, yaw);
    spin(column, 0, 1, roll);
    matrix.set(column, axis * 4);
  }
  matrix.set([...at, 1], 12);
  return matrix;
}

/** What MediaPipe returns for one face. */
export function faceResult(
  matrix: ArrayLike<number> = headMatrix(),
  shapes: Record<string, number> = {}
) {
  return {
    faceLandmarks: [[{ x: 0.5, y: 0.5, z: 0 }]],
    faceBlendshapes: [
      {
        categories: Object.entries(shapes).map(([categoryName, score]) => ({
          categoryName,
          score,
        })),
      },
    ],
    facialTransformationMatrixes: [{ rows: 4, columns: 4, data: matrix }],
  };
}

export const noFace = { faceLandmarks: [], faceBlendshapes: [], facialTransformationMatrixes: [] };

/** The model every tracker of the test gets. `sees` is its answer for the next frames. */
export const faceModel = {
  sees: (): unknown => faceResult(),
  /** Timestamps of all frames that were analysed. */
  analysed: [] as number[],
  /** Set to hold back the end of the model download. */
  download: Promise.resolve() as Promise<void>,
  requested: 0,
  closed: 0,
  reset(): void {
    this.sees = () => faceResult();
    this.analysed = [];
    this.download = Promise.resolve();
    this.requested = 0;
    this.closed = 0;
  },
};

export const FilesetResolver = { forVisionTasks: async () => ({}) };

export const FaceLandmarker = {
  async createFromOptions() {
    faceModel.requested += 1;
    await faceModel.download;
    return {
      detectForVideo(_video: unknown, timestamp: number) {
        faceModel.analysed.push(timestamp);
        return faceModel.sees();
      },
      close: () => void (faceModel.closed += 1),
    };
  },
};

/** Installs a camera as `navigator.mediaDevices`; undo with `vi.unstubAllGlobals()`. */
export function plugInCamera(permission: Promise<void> = Promise.resolve()) {
  const track = Object.assign(new ListeningTarget(), { readyState: 'live', stop: vi.fn() });
  const getUserMedia = vi.fn(async () => {
    await permission;
    return { getTracks: () => [track], getVideoTracks: () => [track] };
  });
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } });
  return { track, getUserMedia };
}

/** How a browser tells new camera frames apart: a callback per frame, or only the playback time. */
export type FrameSignal = 'frame callback' | 'playback time';

/** A playing `<video>`. With frame callbacks its `currentTime` stands still, as on some streams. */
export class FakeVideo {
  readyState = 4;
  videoWidth = 640;
  videoHeight = 480;
  currentTime = 0;
  paused = true;
  srcObject: unknown = null;
  readonly ownerDocument = new FakePage();
  readonly play = vi.fn(async (): Promise<void> => {
    this.paused = false;
  });
  /** Every frame request ever made, with whether it still waits. */
  readonly requests: Array<{ run: () => void; waits: boolean }> = [];
  declare requestVideoFrameCallback?: (callback: VideoFrameRequestCallback) => number;
  declare cancelVideoFrameCallback?: (id: number) => void;

  constructor(readonly signal: FrameSignal = 'playback time') {
    if (signal === 'playback time') return;
    this.requestVideoFrameCallback = (callback) =>
      this.requests.push({
        run: () => callback(performance.now(), {} as VideoFrameCallbackMetadata),
        waits: true,
      });
    this.cancelVideoFrameCallback = (id) => void (this.requests[id - 1].waits = false);
  }

  get element(): HTMLVideoElement {
    return this as unknown as HTMLVideoElement;
  }

  get waiting(): number {
    return this.requests.filter((request) => request.waits).length;
  }

  /** The camera delivers one more picture. */
  showFrame(): void {
    if (this.signal === 'playback time') {
      this.currentTime += 1 / 30;
      return;
    }
    for (const request of this.requests.filter(({ waits }) => waits)) {
      request.waits = false;
      request.run();
    }
  }
}
