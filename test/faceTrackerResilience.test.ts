import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  WebcamFaceTracker,
  computeMonotonicVideoTimestampMs,
  createDefaultTrackingConfig,
  isVideoFrameReady,
  mapWebcamHeadAngles,
} from '../src/tracking.ts';
import {
  FakeVideo,
  faceModel,
  faceResult,
  headMatrix,
  noFace,
  plugInCamera,
} from './helpers/fakeWebcam.ts';

vi.mock('@mediapipe/tasks-vision', () => import('./helpers/fakeWebcam.ts'));

const config = createDefaultTrackingConfig({ mode: 'webcam', mirror: true });

/** A tracker that has been started on a video by its public `start()`. */
async function startTracking() {
  const camera = plugInCamera();
  const video = new FakeVideo();
  const tracker = new WebcamFaceTracker();
  await tracker.start(video.element);
  return {
    camera,
    video,
    tracker,
    draw: () => tracker.step(config),
    drawNewFrame() {
      video.showFrame();
      return tracker.step(config);
    },
  };
}

beforeEach(() => faceModel.reset());
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('frames handed to the face model', () => {
  it.each([
    ['no element', null, false],
    ['metadata only', { readyState: 1 }, false],
    ['no width yet', { videoWidth: 0 }, false],
    ['no height yet', { videoHeight: 0 }, false],
    ['unknown width', { videoWidth: NaN }, false],
    ['unknown height', { videoHeight: Infinity }, false],
    ['current picture', { readyState: 2 }, true],
    ['buffered ahead', {}, true],
  ])('readiness with %s', (_name, change, ready) => {
    const video = change && { readyState: 4, videoWidth: 320, videoHeight: 240, ...change };
    expect(isVideoFrameReady(video)).toBe(ready);
  });

  it('waits until the picture has a size', async () => {
    const { video, drawNewFrame } = await startTracking();
    Object.assign(video, { videoWidth: 0, videoHeight: 0 });
    const early = drawNewFrame();
    expect(faceModel.analysed).toHaveLength(0);
    expect(early.params).toBeNull();
    expect(early.telemetry.faceDetected).toBe(false);

    Object.assign(video, { videoWidth: 1280, videoHeight: 720 });
    expect(drawNewFrame().telemetry.faceDetected).toBe(true);
    expect(faceModel.analysed).toHaveLength(1);
  });

  it('makes a whole, rising timestamp from any clock reading', () => {
    const next = computeMonotonicVideoTimestampMs;
    // First frame: the clock itself, rounded down and never negative.
    expect([next(0, -1), next(-3, -1), next(77.8, -1), next(31.6, NaN)]).toEqual([0, 0, 77, 31]);
    // Later frames: the clock when it moved on, otherwise one more than before.
    expect(next(250.9, 200)).toBe(250);
    expect(next(200.9, 200)).toBe(201);
    expect(next(12, 200)).toBe(201);
    expect(next(NaN, 200)).toBe(201);
    expect(next(200, 200.6)).toBe(201);
  });

  it('keeps timestamps rising over a coarse clock, a clock set back, and a restart', async () => {
    const { video, tracker, drawNewFrame } = await startTracking();
    const clock = vi.spyOn(performance, 'now');
    const drawAt = (ms: number) => {
      clock.mockReturnValue(ms);
      drawNewFrame();
    };
    drawAt(5000.4);
    drawAt(5000.6);
    drawAt(4990);
    // The model outlives the session, and it refuses a timestamp it has already passed.
    tracker.stop();
    await tracker.start(video.element);
    drawAt(4995);
    drawAt(6000.2);
    expect(faceModel.analysed).toEqual([5000, 5001, 5002, 5003, 6000]);
    expect(faceModel.requested).toBe(1);
  });
});

describe('frames without a usable face', () => {
  it('survives a model error and an empty landmark list, then finds the face again', async () => {
    const { draw, drawNewFrame } = await startTracking();
    const expectNoFace = ({ params, telemetry }: ReturnType<typeof draw>) => {
      expect(params).toBeNull();
      expect(telemetry).toMatchObject({ active: true, faceDetected: false });
    };
    expect(drawNewFrame().params).not.toBeNull();

    faceModel.sees = () => {
      throw new Error('GPU device lost');
    };
    expectNoFace(drawNewFrame());
    expectNoFace(draw());

    faceModel.sees = () => ({ ...noFace, faceLandmarks: [[]] });
    expectNoFace(drawNewFrame());
    expectNoFace(draw());

    faceModel.sees = () => faceResult();
    expect(drawNewFrame().telemetry.faceDetected).toBe(true);
  });

  it('repeats the telemetry of the last frame until a new one arrives', async () => {
    const { draw, drawNewFrame } = await startTracking();
    // Wide eyes open the lids past 1, which must not turn into a negative blink.
    const shapes = { eyeBlinkLeft: 0.04, eyeBlinkRight: 0.11, eyeWideLeft: 1, eyeWideRight: 1 };
    faceModel.sees = () => faceResult(headMatrix({ yaw: 17, pitch: 9 }), shapes);
    const fresh = drawNewFrame().telemetry;
    expect(fresh).toMatchObject({ faceDetected: true, eyeBlinkL: 0.04, eyeBlinkR: 0.11 });
    expect(Math.abs(fresh.headYaw)).toBeGreaterThan(10);
    expect(draw().telemetry).toEqual(fresh);
    expect(faceModel.analysed).toHaveLength(1);

    faceModel.sees = () => noFace;
    for (const lost of [drawNewFrame(), draw()]) {
      expect(lost.params).toBeNull();
      expect(lost.telemetry).toMatchObject({ faceDetected: false, headYaw: 0, eyeBlinkR: 0 });
    }
  });
});

describe('head angles', () => {
  it('measures the short way round when pose and neutral lie on both sides of 180 degrees', () => {
    const pose = { yaw: -178, pitch: 179, roll: -176 };
    const neutral = { yaw: 178, pitch: -178, roll: 179 };
    const direct = mapWebcamHeadAngles(pose, neutral, 1, false);
    expect(direct.yawDeg).toBeCloseTo(4 * 1.18, 6);
    expect(direct.pitchDeg).toBeCloseTo(3 * 1.28, 6);
    expect(direct.rollDeg).toBeCloseTo(-5 * 1.08, 6);
  });

  it('falls back to normal smoothing when the setting is not a number', async () => {
    const { video, tracker } = await startTracking();
    faceModel.sees = () => faceResult(headMatrix({ yaw: 8 }), { jawOpen: 0.4 });
    for (let i = 0; i < 3; i++) {
      video.showFrame();
      const { params } = tracker.step({ ...config, smoothing: NaN });
      expect(Object.values(params!).filter((value) => !Number.isFinite(value))).toEqual([]);
      expect(params!.ParamMouthOpenY).toBeGreaterThan(0);
    }
  });
});
