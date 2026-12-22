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
  it.each<[WebcamFpsLimit, number]>([
    [0, 60],
    [60, 60],
    [30, 30],
  ])('opens the camera for cap %i at %i FPS', async (limit, fps) => {
    const camera = createCamera();
    const tracker = createTracker();
    await tracker.setCaptureFpsLimit(limit);
    await tracker.start(asElement(createVideo()));

    expect(camera.opened).toHaveLength(1);
    expect(camera.opened[0].frameRate).toEqual({ ideal: fps });
    // 60 FPS stays a preference, so a 30 FPS camera still opens.
    expect(camera.opened[0].advanced?.[0].frameRate).toEqual(fps === 60 ? { min: 50 } : undefined);
    expect(camera.applied).toHaveLength(0);
    tracker.stop();
  });

  it('asks for 60 FPS when no cap was ever set', async () => {
    const camera = createCamera();
    const tracker = createTracker();
    await tracker.start(asElement(createVideo()));
    expect(camera.opened[0].frameRate).toEqual({ ideal: 60 });
    tracker.stop();
  });

  it('moves a running camera to a new cap without reopening it', async () => {
    const camera = createCamera();
    const tracker = createTracker();
    await tracker.start(asElement(createVideo()));

    await tracker.setCaptureFpsLimit(60);
    expect(camera.applied).toHaveLength(0);
    await tracker.setCaptureFpsLimit(30);
    await tracker.setCaptureFpsLimit(30);
    await tracker.setCaptureFpsLimit(0);

    expect(camera.applied.map((c) => c.frameRate)).toEqual([{ ideal: 30 }, { ideal: 60 }]);
    expect(camera.opened).toHaveLength(1);
    expect(tracker.isRunning()).toBe(true);
    tracker.stop();
  });

  it('applies a cap chosen while the camera is still opening', async () => {
    const camera = createCamera();
    camera.holdPrompt();
    const tracker = createTracker();
    const starting = tracker.start(asElement(createVideo()));
    await tracker.setCaptureFpsLimit(30);
    expect(camera.applied).toHaveLength(0);
    camera.allow();
    await starting;

    expect(camera.applied.map((c) => c.frameRate)).toEqual([{ ideal: 30 }]);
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
    expect(camera.applied).toHaveLength(2);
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
});
