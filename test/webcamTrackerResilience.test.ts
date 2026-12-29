import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { WebcamFaceTracker, createDefaultTrackingConfig } from '../src/tracking.ts';
import { openPromise } from './helpers/fakePage.ts';
import {
  FakeVideo,
  faceModel,
  faceResult,
  headMatrix,
  noFace,
  plugInCamera,
  type FrameSignal,
} from './helpers/fakeWebcam.ts';

vi.mock('@mediapipe/tasks-vision', () => import('./helpers/fakeWebcam.ts'));

const config = createDefaultTrackingConfig({ mode: 'webcam', mirror: true });
const straight = () => faceResult();
const turned = () => faceResult(headMatrix({ yaw: 16, pitch: -12, at: [3, 1, -45] }));

/** Draws one screen frame, first letting the camera deliver a picture of what `sees` returns. */
function film(tracker: WebcamFaceTracker, video: FakeVideo, sees: () => unknown) {
  faceModel.sees = sees;
  video.showFrame();
  return tracker.step(config);
}

async function startTracking(signal: FrameSignal) {
  const camera = plugInCamera();
  const video = new FakeVideo(signal);
  const tracker = new WebcamFaceTracker();
  await tracker.start(video.element);
  return { camera, video, tracker };
}

beforeEach(() => faceModel.reset());
afterEach(() => vi.unstubAllGlobals());

describe.each<FrameSignal>(['frame callback', 'playback time'])(
  'webcam tracker told of new frames by %s',
  (signal) => {
    it('shows nothing after discardCachedFrame() until the camera delivers a newer frame', async () => {
      const { tracker, video } = await startTracking(signal);
      expect(film(tracker, video, turned).params).not.toBeNull();

      video.showFrame();
      tracker.discardCachedFrame();
      const idle = { params: null, telemetry: { active: false, faceDetected: false } };
      expect(tracker.step(config)).toMatchObject(idle);
      // A moment without a decoded picture does not make the discarded frame new again.
      video.readyState = 0;
      expect(tracker.step(config)).toMatchObject(idle);
      video.readyState = 4;
      expect(tracker.step(config)).toMatchObject(idle);
      expect(faceModel.analysed).toHaveLength(1);

      expect(film(tracker, video, turned).telemetry).toMatchObject({
        active: true,
        faceDetected: true,
      });
    });

    it('can discard the first camera frame while the model is still loading', async () => {
      const download = openPromise();
      faceModel.download = download.promise;
      const camera = plugInCamera();
      const video = new FakeVideo(signal);
      const tracker = new WebcamFaceTracker();
      const started = tracker.start(video.element);
      await vi.waitFor(() => expect(video.play).toHaveBeenCalled());
      await vi.waitFor(() => expect(camera.track.listenersOf('ended')).toBe(1));
      video.showFrame();
      tracker.discardCachedFrame();
      download.resolve();
      await started;

      expect(tracker.step(config).telemetry.active).toBe(false);
      expect(film(tracker, video, straight).telemetry.faceDetected).toBe(true);
    });

    it('calibrates on the first newer frame with a sound pose, for the latest request only', async () => {
      const { tracker, video } = await startTracking(signal);
      expect(Math.abs(film(tracker, video, turned).telemetry.headYaw)).toBeGreaterThan(10);

      // The camera has already delivered this frame when the user asks.
      video.showFrame();
      const replaced = vi.fn();
      const confirmed = vi.fn();
      tracker.calibrateOnNextPose(replaced);
      tracker.calibrateOnNextPose(confirmed);
      tracker.step(config);

      const broken = headMatrix({ yaw: 16 });
      broken[9] = NaN;
      film(tracker, video, () => noFace);
      film(tracker, video, () => faceResult(broken));
      film(tracker, video, () => faceResult([1, 0, 0, 0]));
      expect(confirmed).not.toHaveBeenCalled();

      const neutral = film(tracker, video, turned);
      expect(confirmed).toHaveBeenCalledTimes(1);
      expect(confirmed.mock.calls[0][0].headYaw).toBeCloseTo(0, 9);
      // Exactly neutral at once, not on its way there from the old angle.
      for (const param of ['ParamAngleX', 'ParamAngleY', 'ParamBodyPosX'] as const)
        expect(neutral.params![param]).toBeCloseTo(0, 9);

      expect(tracker.step(config).telemetry.headYaw).toBeCloseTo(0, 9);
      expect(Math.abs(film(tracker, video, straight).telemetry.headYaw)).toBeGreaterThan(10);
      expect(confirmed).toHaveBeenCalledTimes(1);
      expect(replaced).not.toHaveBeenCalled();
    });

    it('forgets discarded frames and a waiting calibration on stop()', async () => {
      const { tracker, video } = await startTracking(signal);
      const confirmed = vi.fn();
      for (let i = 0; i < 20; i++) film(tracker, video, turned);
      tracker.discardCachedFrame();
      tracker.calibrateOnNextPose(confirmed);
      tracker.stop();

      // The next session counts its frames from the beginning.
      video.currentTime = 0;
      await tracker.start(video.element);
      expect(film(tracker, video, turned).telemetry.faceDetected).toBe(true);
      video.currentTime = 100;
      expect(film(tracker, video, turned).telemetry.faceDetected).toBe(true);
      expect(confirmed).not.toHaveBeenCalled();
    });

    it.each([0, 900])(
      'drops a waiting calibration with the old video when the new one is at %i s',
      async (secondsInto) => {
        const { tracker, video } = await startTracking(signal);
        video.currentTime = 300;
        film(tracker, video, turned);
        const forOldVideo = vi.fn();
        tracker.calibrateOnNextPose(forOldVideo);

        const next = new FakeVideo(signal);
        next.currentTime = secondsInto;
        await tracker.attachVideo(next.element);
        for (let i = 0; i < 3; i++) film(tracker, next, turned);
        expect(forOldVideo).not.toHaveBeenCalled();

        const forNewVideo = vi.fn();
        tracker.calibrateOnNextPose(forNewVideo);
        film(tracker, next, turned);
        expect(forNewVideo).toHaveBeenCalledTimes(1);
      }
    );
  }
);

describe('webcam tracker and its video element', () => {
  it('plays a video again that the browser paused in the background', async () => {
    const { tracker, video } = await startTracking('frame callback');
    const page = video.ownerDocument;
    video.play.mockClear();

    video.paused = true;
    page.hide();
    expect(video.play).not.toHaveBeenCalled();
    page.show();
    expect(video.play).toHaveBeenCalledTimes(1);
    expect(video.paused).toBe(false);
    page.show();
    expect(video.play).toHaveBeenCalledTimes(1);

    // Vitest fails the run if this rejection is left unhandled.
    video.paused = true;
    video.play.mockRejectedValueOnce(new DOMException('gesture needed', 'NotAllowedError'));
    page.show();
    await new Promise((resolve) => setTimeout(resolve));
    expect(video.play).toHaveBeenCalledTimes(2);
    expect(tracker.isRunning()).toBe(true);
    tracker.stop();
  });

  it('releases camera, model, frame callback and page listener on dispose()', async () => {
    const { camera, tracker, video } = await startTracking('frame callback');
    const page = video.ownerDocument;
    expect([video.waiting, page.listenersOf('visibilitychange')]).toEqual([1, 1]);

    tracker.dispose();
    expect(tracker.isRunning()).toBe(false);
    expect(camera.track.stop).toHaveBeenCalledTimes(1);
    expect(faceModel.closed).toBe(1);
    expect([video.waiting, page.listenersOf('visibilitychange')]).toEqual([0, 0]);
    expect(video.srcObject).toBeNull();

    video.play.mockClear();
    video.paused = true;
    page.show();
    expect(video.play).not.toHaveBeenCalled();

    // The closed model is not used again.
    await tracker.start(video.element);
    expect(faceModel.requested).toBe(2);
  });

  it('ignores an interrupted play() of an attachment that has been replaced', async () => {
    const { tracker, video } = await startTracking('frame callback');
    const first = openPromise();
    const popup = new FakeVideo('frame callback');
    popup.play.mockReturnValueOnce(first.promise);

    const interrupted = tracker.attachVideo(popup.element);
    await tracker.attachVideo(video.element);
    await tracker.attachVideo(popup.element);
    first.reject(new DOMException('interrupted by a new load request', 'AbortError'));
    await expect(interrupted).resolves.toBeUndefined();

    expect(popup.waiting).toBe(1);
    expect(film(tracker, popup, straight).telemetry.faceDetected).toBe(true);
  });

  it('does not count a late frame callback of an earlier session', async () => {
    const { tracker, video } = await startTracking('frame callback');
    const [late] = video.requests;
    tracker.stop();
    await tracker.start(video.element);
    film(tracker, video, straight);
    const { length: requested } = video.requests;

    // Some browsers still run a callback that was cancelled in the same tick.
    late.run();
    tracker.step(config);
    expect(faceModel.analysed).toHaveLength(1);
    expect(video.requests).toHaveLength(requested);
  });
});

describe('webcam tracker start', () => {
  it('asks for the camera and the model together, and gives both back when stopped meanwhile', async () => {
    const permission = openPromise();
    const download = openPromise();
    faceModel.download = download.promise;
    const camera = plugInCamera(permission.promise);
    const tracker = new WebcamFaceTracker();
    const started = tracker.start(new FakeVideo().element);
    await vi.waitFor(() => expect(faceModel.requested).toBe(1));
    expect(camera.getUserMedia).toHaveBeenCalledTimes(1);

    tracker.stop();
    permission.resolve();
    download.resolve();
    await started;
    expect(camera.track.stop).toHaveBeenCalledTimes(1);
    expect(faceModel.closed).toBe(1);
    expect(tracker.isRunning()).toBe(false);
  });

  it('ends at once, and says so once, when the camera is already gone', async () => {
    const camera = plugInCamera();
    camera.track.readyState = 'ended';
    const onEnded = vi.fn();
    const tracker = new WebcamFaceTracker();
    await tracker.start(new FakeVideo().element, undefined, onEnded);
    expect(onEnded).toHaveBeenCalledTimes(1);
    expect(camera.track.stop).toHaveBeenCalledTimes(1);
    expect(tracker.isRunning()).toBe(false);
  });
});
