import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  WebcamFaceTracker,
  createDefaultTrackingConfig,
  type WebcamFpsLimit,
} from '../src/sdk/tracking.ts';

type FrameCallback = (now: number, metadata: { presentedFrames: number }) => void;

function createCamera(reportedFps = 30) {
  const opened: MediaTrackConstraints[] = [];
  const applied: MediaTrackConstraints[] = [];
  let refuse = false;
  const track = {
    readyState: 'live',
    stop() {},
    addEventListener() {},
    removeEventListener() {},
    getSettings: () => ({ frameRate: reportedFps }),
    async applyConstraints(constraints: MediaTrackConstraints) {
      applied.push(constraints);
      if (refuse) throw new DOMException('refused', 'OverconstrainedError');
    },
  };
  const stream = { getTracks: () => [track], getVideoTracks: () => [track] };
  let release: () => void = () => {};
  let held = false;
  vi.stubGlobal('navigator', {
    mediaDevices: {
      getUserMedia: async ({ video }: { video: MediaTrackConstraints }) => {
        opened.push(video);
        if (held) await new Promise<void>((resolve) => (release = resolve));
        return stream;
      },
    },
  });
  return {
    opened,
    applied,
    refuseChanges: (value: boolean) => (refuse = value),
    holdPrompt: () => (held = true),
    allow: () => release(),
  };
}

function createVideo() {
  let callback: FrameCallback | null = null;
  return {
    readyState: 4,
    videoWidth: 640,
    videoHeight: 480,
    currentTime: 0,
    srcObject: null as unknown,
    async play() {},
    requestVideoFrameCallback(cb: FrameCallback) {
      callback = cb;
      return 1;
    },
    cancelVideoFrameCallback() {
      callback = null;
    },
    emitFrame(now: number, presentedFrames: number) {
      const cb = callback;
      callback = null;
      cb?.(now, { presentedFrames });
    },
  };
}

function createTracker() {
  const tracker = new WebcamFaceTracker();
  Object.assign(tracker, {
    landmarker: { detectForVideo: () => ({ faceLandmarks: [] }), close() {} },
  });
  return tracker;
}

const asElement = (video: ReturnType<typeof createVideo>) => video as unknown as HTMLVideoElement;
const config = createDefaultTrackingConfig({ mode: 'webcam' });

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('webcam capture frame rate', () => {
  it.each<[WebcamFpsLimit | undefined, number]>([
    [undefined, 60],
    [0, 60],
    [60, 60],
    [30, 30],
  ])('captures for cap %s at %i FPS', async (limit, fps) => {
    const camera = createCamera();
    const tracker = createTracker();
    if (limit !== undefined) await tracker.setCaptureFpsLimit(limit);
    await tracker.start(asElement(createVideo()));

    // A 60 FPS preference while opening could select a different device.
    expect(camera.opened.map((c) => c.frameRate)).toEqual([{ ideal: 30 }]);
    expect(camera.opened[0].advanced).toBeUndefined();
    expect(camera.applied.map((c) => c.frameRate)).toEqual(fps === 60 ? [{ ideal: 60 }] : []);
    if (fps === 60) expect(camera.applied[0].advanced?.[0].frameRate).toEqual({ min: 50 });
    tracker.stop();
  });

  it('moves a running camera to a new cap without reopening it', async () => {
    const camera = createCamera();
    const tracker = createTracker();
    await tracker.start(asElement(createVideo()));

    await tracker.setCaptureFpsLimit(60);
    expect(camera.applied).toHaveLength(1);
    await tracker.setCaptureFpsLimit(30);
    await tracker.setCaptureFpsLimit(30);
    await tracker.setCaptureFpsLimit(0);

    expect(camera.applied.map((c) => c.frameRate)).toEqual([
      { ideal: 60 },
      { ideal: 30 },
      { ideal: 60 },
    ]);
    expect(camera.opened).toHaveLength(1);
    expect(tracker.isRunning()).toBe(true);
    tracker.stop();
  });

  it('applies a cap chosen while the camera is still opening', async () => {
    const camera = createCamera();
    camera.holdPrompt();
    const tracker = createTracker();
    await tracker.setCaptureFpsLimit(30);
    const starting = tracker.start(asElement(createVideo()));
    await tracker.setCaptureFpsLimit(60);
    expect(camera.applied).toHaveLength(0);
    camera.allow();
    await starting;

    expect(camera.applied.map((c) => c.frameRate)).toEqual([{ ideal: 60 }]);
    tracker.stop();
  });

  it('keeps tracking when the camera refuses a change, and retries on the next request', async () => {
    const camera = createCamera();
    camera.refuseChanges(true);
    const tracker = createTracker();
    await tracker.start(asElement(createVideo()));
    await expect(tracker.setCaptureFpsLimit(30)).resolves.toBeUndefined();
    expect(tracker.isRunning()).toBe(true);

    camera.refuseChanges(false);
    await tracker.setCaptureFpsLimit(30);
    expect(camera.applied.map((c) => c.frameRate)).toEqual([
      { ideal: 60 },
      { ideal: 30 },
      { ideal: 30 },
    ]);
    tracker.stop();
  });

  it('reports the measured rate instead of the rate the camera claims', async () => {
    createCamera(60);
    const video = createVideo();
    const tracker = createTracker();
    await tracker.start(asElement(video));
    expect(tracker.step(config).telemetry.cameraFps).toBe(60);

    // A dim room: the camera claims 60 but delivers 24, and every other callback is missed.
    for (let i = 0; i <= 15; i += 1) video.emitFrame(1000 + i * (2000 / 24), 1 + i * 2);
    expect(tracker.step(config).telemetry.cameraFps).toBe(24);

    // A hidden tab is not a slow camera.
    video.emitFrame(60_000, 40);
    expect(tracker.step(config).telemetry.cameraFps).toBe(24);

    tracker.stop();
    expect(tracker.step(config).telemetry.cameraFps).toBeUndefined();
  });

  it('reports 0 when a camera stops sending frames without ending', async () => {
    createCamera(60);
    const clock = vi.spyOn(performance, 'now').mockReturnValue(1000);
    const video = createVideo();
    const tracker = createTracker();
    await tracker.start(asElement(video));
    for (let i = 0; i <= 60; i += 1) video.emitFrame(1000 + i * (1000 / 60), i);
    clock.mockReturnValue(2000);
    expect(tracker.step(config).telemetry.cameraFps).toBe(60);
    clock.mockReturnValue(4000);
    expect(tracker.step(config).telemetry.cameraFps).toBe(0);
    tracker.stop();
    clock.mockRestore();
  });

  it('keeps the body still when a new camera mode crops the picture', async () => {
    createCamera();
    const video = createVideo();
    const tracker = createTracker();
    let position = [0, 0, -40];
    Object.assign(tracker, {
      landmarker: {
        detectForVideo: () => ({
          faceLandmarks: [[{ x: 0.5, y: 0.5, z: 0 }]],
          faceBlendshapes: [{ categories: [] }],
          facialTransformationMatrixes: [
            { data: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...position, 1]) },
          ],
        }),
        close() {},
      },
    });
    let frame = 0;
    const see = (next: number[]) => {
      position = next;
      frame += 1;
      video.emitFrame(frame * 33, frame);
      return tracker.step({ ...config, smoothing: 0 }).params;
    };
    await tracker.start(asElement(video));
    see([4, 2, -40]);
    tracker.calibrateNeutral();
    for (let i = 0; i < 500; i += 1) see([4, 2, -40]);

    // 4:3 to a vertically cropped 16:9 picture: the same person looks a quarter closer.
    video.videoWidth = 1280;
    video.videoHeight = 720;
    for (let i = 0; i < 30; i += 1) see([4, 2, -30]);
    const still = see([4, 2, -30]);
    expect(still?.ParamBodyPosX).toBeCloseTo(0, 3);
    expect(still?.ParamBodyPosY).toBeCloseTo(0, 3);
    expect(still?.ParamBodyPosZ).toBeCloseTo(0, 3);

    // Really leaning in still registers.
    for (let i = 0; i < 30; i += 1) see([4, 2, -22]);
    expect(see([4, 2, -22])?.ParamBodyPosZ).toBeGreaterThan(0.3);
    tracker.stop();
  });
});
