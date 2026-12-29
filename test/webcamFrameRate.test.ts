import { describe, expect, it } from 'vitest';
import {
  WebcamFaceTracker,
  createDefaultTrackingConfig,
  createWebcamFramePacer,
  mergeTrackingConfig,
  normalizeWebcamFpsLimit,
  shouldPaceWebcamFrame,
  type FaceTrackingConfig,
} from '../src/sdk/tracking.ts';
import { faceResult } from './helpers/fakeWebcam.ts';

function countPassedFrames(refreshHz: number, limitFps: number, seconds = 2): number {
  const perFrameMs = 1000 / refreshHz;
  const totalFrames = Math.round(seconds * refreshHz);
  const pacer = createWebcamFramePacer();
  let passed = 0;
  let now = 0;
  for (let i = 0; i < totalFrames; i += 1) {
    now += perFrameMs;
    if (shouldPaceWebcamFrame(pacer, now, limitFps)) passed += 1;
  }
  return passed;
}

interface FakeRvfcVideo {
  readyState: number;
  videoWidth: number;
  videoHeight: number;
  currentTime: number;
  srcObject: unknown;
  play: () => Promise<void>;
  requestVideoFrameCallback: (cb: VideoFrameRequestCallback) => number;
  cancelVideoFrameCallback: (id: number) => void;
  emitFrame: () => void;
  pendingCount: () => number;
  cancelledIds: number[];
}

function createRvfcVideo(): FakeRvfcVideo {
  let nextId = 1;
  const pending = new Map<number, VideoFrameRequestCallback>();
  const cancelled: number[] = [];
  const video: FakeRvfcVideo = {
    readyState: 4,
    videoWidth: 640,
    videoHeight: 480,
    currentTime: 0,
    srcObject: null,
    async play() {},
    requestVideoFrameCallback(cb) {
      const id = nextId;
      nextId += 1;
      pending.set(id, cb);
      return id;
    },
    cancelVideoFrameCallback(id) {
      cancelled.push(id);
      pending.delete(id);
    },
    emitFrame() {
      const entries = Array.from(pending.entries());
      pending.clear();
      for (const [, cb] of entries) {
        cb(performance.now(), {
          presentedFrames: 1,
          mediaTime: video.currentTime,
        } as VideoFrameCallbackMetadata);
      }
    },
    pendingCount() {
      return pending.size;
    },
    cancelledIds: cancelled,
  };
  return video;
}

describe('webcam frame rate pacing and rVFC deduplication', () => {
  it('defaults webcamFpsLimit to unlimited and sanitizes patch values', () => {
    const base = createDefaultTrackingConfig();
    expect(base.webcamFpsLimit).toBe(0);

    expect(mergeTrackingConfig(base, { webcamFpsLimit: 30 }).webcamFpsLimit).toBe(30);
    expect(mergeTrackingConfig(base, { webcamFpsLimit: 60 }).webcamFpsLimit).toBe(60);
    expect(mergeTrackingConfig(base, { webcamFpsLimit: 0 }).webcamFpsLimit).toBe(0);

    const with60 = mergeTrackingConfig(base, { webcamFpsLimit: 60 });
    for (const invalid of [45, -1, Number.NaN, '60', null, undefined]) {
      expect(
        mergeTrackingConfig(with60, {
          webcamFpsLimit: invalid as unknown as FaceTrackingConfig['webcamFpsLimit'],
        }).webcamFpsLimit
      ).toBe(60);
    }
    expect(normalizeWebcamFpsLimit(30)).toBe(30);
    expect(normalizeWebcamFpsLimit(60)).toBe(60);
    expect(normalizeWebcamFpsLimit(0)).toBe(0);
    expect(normalizeWebcamFpsLimit(120)).toBe(0);
  });

  it('averages to the selected cap on high-refresh displays', () => {
    expect(countPassedFrames(144, 0, 1)).toBe(144);
    expect(countPassedFrames(60, 60, 2)).toBe(120);
    expect(countPassedFrames(60, 30, 2)).toBe(60);

    for (const hz of [120, 144, 240]) {
      const fps60 = countPassedFrames(hz, 60, 2);
      expect(fps60).toBeGreaterThanOrEqual(118);
      expect(fps60).toBeLessThanOrEqual(122);
      const fps30 = countPassedFrames(hz, 30, 2);
      expect(fps30).toBeGreaterThanOrEqual(58);
      expect(fps30).toBeLessThanOrEqual(62);
    }
  });

  it('resets when disabled, re-enabled, or cap changes, and does not burst after stalls', () => {
    const pacer = createWebcamFramePacer();
    expect(shouldPaceWebcamFrame(pacer, 0, 0)).toBe(true);
    expect(shouldPaceWebcamFrame(pacer, 10, 30)).toBe(true);
    expect(shouldPaceWebcamFrame(pacer, 20, 30)).toBe(false);
    expect(shouldPaceWebcamFrame(pacer, 20, 0)).toBe(true);
    expect(shouldPaceWebcamFrame(pacer, 21, 30)).toBe(true);
    expect(shouldPaceWebcamFrame(pacer, 30, 30)).toBe(false);
    expect(shouldPaceWebcamFrame(pacer, 45, 60)).toBe(true);

    const stalled = createWebcamFramePacer();
    expect(shouldPaceWebcamFrame(stalled, 0, 30)).toBe(true);
    expect(shouldPaceWebcamFrame(stalled, 5000, 30)).toBe(true);
    expect(shouldPaceWebcamFrame(stalled, 5001, 30)).toBe(false);
  });

  it('dedupes inference by requestVideoFrameCallback frames even when currentTime advances continuously', async () => {
    const tracker = new WebcamFaceTracker();
    const video = createRvfcVideo();
    let detectCalls = 0;
    const fakeStream = () => ({ getTracks: () => [{ stop() {}, addEventListener() {} }] });
    Object.assign(tracker, {
      stream: fakeStream(),
      landmarker: {
        detectForVideo() {
          detectCalls += 1;
          return faceResult();
        },
      },
    });
    const cfg = createDefaultTrackingConfig({ mode: 'webcam', mirror: true });

    await tracker.attachVideo(video as unknown as HTMLVideoElement);
    Object.assign(tracker, { running: true });
    expect(video.pendingCount()).toBe(1);

    video.currentTime = 0.1;
    video.emitFrame();
    const first = tracker.step(cfg);
    expect(detectCalls).toBe(1);
    expect(first.params).toBeTruthy();

    for (let i = 0; i < 12; i += 1) {
      video.currentTime += 0.005;
      const cached = tracker.step(cfg);
      expect(cached.params).toBeTruthy();
      expect(detectCalls).toBe(1);
    }

    video.currentTime += 0.033;
    video.emitFrame();
    tracker.step(cfg);
    expect(detectCalls).toBe(2);
    tracker.step(cfg);
    expect(detectCalls).toBe(2);

    video.emitFrame();
    video.emitFrame();
    tracker.step(cfg);
    expect(detectCalls).toBe(3);

    const callsBeforeStop = detectCalls;
    tracker.stop();
    expect(video.pendingCount()).toBe(0);
    expect(video.cancelledIds.length).toBeGreaterThanOrEqual(1);
    video.emitFrame();
    expect(detectCalls).toBe(callsBeforeStop);

    Object.assign(tracker, {
      stream: fakeStream(),
      landmarker: {
        detectForVideo() {
          detectCalls += 1;
          return faceResult();
        },
      },
    });
    await tracker.attachVideo(video as unknown as HTMLVideoElement);
    Object.assign(tracker, { running: true });
    video.emitFrame();
    const resumed = tracker.step(cfg);
    expect(detectCalls).toBe(callsBeforeStop + 1);
    expect(resumed.params).toBeTruthy();
  });

  it('clears the old video frame watcher when switching video elements', async () => {
    const tracker = new WebcamFaceTracker();
    const firstVideo = createRvfcVideo();
    const secondVideo = createRvfcVideo();
    let detectCalls = 0;
    const fakeStream = () => ({ getTracks: () => [{ stop() {}, addEventListener() {} }] });
    Object.assign(tracker, {
      stream: fakeStream(),
      landmarker: {
        detectForVideo() {
          detectCalls += 1;
          return faceResult();
        },
      },
    });
    const cfg = createDefaultTrackingConfig({ mode: 'webcam', mirror: true });

    await tracker.attachVideo(firstVideo as unknown as HTMLVideoElement);
    Object.assign(tracker, { running: true });
    firstVideo.currentTime = 0.1;
    firstVideo.emitFrame();
    tracker.step(cfg);
    expect(detectCalls).toBe(1);

    await tracker.attachVideo(secondVideo as unknown as HTMLVideoElement);
    Object.assign(tracker, { running: true });
    expect(firstVideo.pendingCount()).toBe(0);
    expect(secondVideo.pendingCount()).toBe(1);
    firstVideo.emitFrame();
    secondVideo.emitFrame();
    tracker.step(cfg);
    expect(detectCalls).toBe(2);
  });

  it('falls back to currentTime dedupe when requestVideoFrameCallback is unsupported', () => {
    const tracker = new WebcamFaceTracker();
    let detectCalls = 0;
    const video = {
      readyState: 4,
      videoWidth: 640,
      videoHeight: 480,
      currentTime: 1,
    };
    Object.assign(tracker, {
      running: true,
      video,
      landmarker: {
        detectForVideo() {
          detectCalls += 1;
          return faceResult();
        },
      },
    });
    const cfg = createDefaultTrackingConfig({ mode: 'webcam', mirror: true });

    tracker.step(cfg);
    expect(detectCalls).toBe(1);
    tracker.step(cfg);
    expect(detectCalls).toBe(1);
    video.currentTime = 1.033;
    tracker.step(cfg);
    expect(detectCalls).toBe(2);
  });
});
