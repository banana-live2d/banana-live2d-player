import { afterEach, describe, expect, it, vi } from 'vitest';
import { WebcamFaceTracker, createDefaultTrackingConfig } from '../src/sdk/tracking.ts';

const config = createDefaultTrackingConfig({ mode: 'webcam' });

/** A head turning steadily, filmed at `cameraFps` and drawn at `displayFps`. */
function createScene(cameraFps: number, displayFps: number) {
  let now = 0;
  let filmedAt = 0;
  let faceVisible = true;
  let detections = 0;
  vi.spyOn(performance, 'now').mockImplementation(() => now);
  const tracker = new WebcamFaceTracker();
  const video = { readyState: 4, videoWidth: 640, videoHeight: 480, currentTime: 0 };
  Object.assign(tracker, {
    running: true,
    video,
    landmarker: {
      detectForVideo() {
        detections += 1;
        if (!faceVisible) return { faceLandmarks: [] };
        const yaw = ((filmedAt * 20 - 20) * Math.PI) / 180;
        const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
        return {
          faceLandmarks: [[{ x: 0.5, y: 0.5, z: 0 }]],
          faceBlendshapes: [{ categories: [] }],
          facialTransformationMatrixes: [
            { data: new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, -40, 1]) },
          ],
        };
      },
    },
  });
  let drawn = 0;
  const draw = () => {
    drawn += 1;
    now = (drawn * 1000) / displayFps;
    const filmed = Math.floor((drawn * cameraFps) / displayFps + 1e-9) / cameraFps;
    if (filmed > video.currentTime) video.currentTime = filmedAt = filmed;
    return tracker.step(config).params?.ParamAngleX;
  };
  return {
    tracker,
    draw,
    drawMany: (count: number) => Array.from({ length: count }, draw) as number[],
    showFace: (visible: boolean) => (faceVisible = visible),
    detections: () => detections,
  };
}

const steps = (values: number[]) => values.slice(1).map((v, i) => Math.abs(v - values[i]));

afterEach(() => {
  vi.restoreAllMocks();
});

describe('webcam motion between camera frames', () => {
  it.each([60, 144])('moves on every frame of a %i Hz display with a 30 FPS camera', (hz) => {
    const scene = createScene(30, hz);
    scene.drawMany(hz);
    const before = scene.detections();
    const moves = steps(scene.drawMany(hz / 2));

    expect(scene.detections() - before).toBe(15);
    expect(Math.min(...moves)).toBeGreaterThan(0);
    // Steady motion stays steady: no frame jumps by a whole camera interval.
    const average = moves.reduce((sum, v) => sum + v, 0) / moves.length;
    expect(Math.max(...moves)).toBeLessThan(average * 1.5);
  });

  it.each([30, 60])('adds no delay when a %i FPS camera keeps up with the drawing', (fps) => {
    const scene = createScene(fps, fps);
    const shown = scene.drawMany(60).at(-1);
    const { smoothed } = scene.tracker as unknown as { smoothed: { ParamAngleX: number } };
    expect(shown).toBe(smoothed.ParamAngleX);
  });

  it('does not slide in from the old pose when the face comes back', () => {
    const scene = createScene(30, 60);
    scene.drawMany(30);
    scene.showFace(false);
    expect(scene.drawMany(60).at(-1)).toBeUndefined();
    scene.showFace(true);
    const back = scene.drawMany(4).filter((v) => v !== undefined);
    expect(Math.abs(back[1] - back[0])).toBeLessThan(1.5);
  });
});
