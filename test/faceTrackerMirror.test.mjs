import { describe, expect, it } from 'vitest';
import {
  mapWebcamBodyPosition,
  mapWebcamHeadAngles,
  matrixToEulerDeg,
  matrixToTranslation,
} from '../src/engine/faceTracker.ts';
import {
  IPhoneVtsTracker,
  hasNonZeroEyeVector,
  mapIphoneBodyPosition,
  mapIphoneEyeGaze,
  mapIphoneHeadAngles,
  wrapAngleDeltaDeg,
} from '../src/engine/iphoneTracker.ts';
import { computeArkitMouthCheekParams } from '../src/engine/arkitMouthCheek.ts';
import { createDefaultTrackingConfig } from '../src/types/live2d.ts';

/** Builds a column-major 4x4 matrix for R = Rz(roll) * Ry(yaw) * Rx(pitch) with translation (tx, ty, tz). */
function composeColumnMajorMatrix(yawDeg, pitchDeg, rollDeg, tx = 0, ty = 0, tz = -40) {
  const rad = Math.PI / 180;
  const cy = Math.cos(yawDeg * rad);
  const sy = Math.sin(yawDeg * rad);
  const cx = Math.cos(pitchDeg * rad);
  const sx = Math.sin(pitchDeg * rad);
  const cz = Math.cos(rollDeg * rad);
  const sz = Math.sin(rollDeg * rad);

  const r00 = cz * cy;
  const r10 = sz * cy;
  const r20 = -sy;
  const r01 = cz * sy * sx - sz * cx;
  const r11 = sz * sy * sx + cz * cx;
  const r21 = cy * sx;
  const r02 = cz * sy * cx + sz * sx;
  const r12 = sz * sy * cx - cz * sx;
  const r22 = cy * cx;

  return new Float32Array([r00, r10, r20, 0, r01, r11, r21, 0, r02, r12, r22, 0, tx, ty, tz, 1]);
}

const ZERO_EYE_CAL = {
  eyeLeftPitch: 0,
  eyeLeftYaw: 0,
  eyeRightPitch: 0,
  eyeRightYaw: 0,
  bsGazeLX: 0,
  bsGazeLY: 0,
  bsGazeRX: 0,
  bsGazeRY: 0,
};

describe('MediaPipe column-major matrix extraction', () => {
  it('recovers ZYX yaw, pitch, and roll angles including gimbal-lock singularity', () => {
    const pose = composeColumnMajorMatrix(18, -11, 14);
    const euler = matrixToEulerDeg(pose);
    expect(euler.yaw).toBeCloseTo(18, 4);
    expect(euler.pitch).toBeCloseTo(-11, 4);
    expect(euler.roll).toBeCloseTo(14, 4);

    const gimbal = composeColumnMajorMatrix(90, 20, 0);
    const singular = matrixToEulerDeg(gimbal);
    expect(singular.yaw).toBeCloseTo(90, 4);
    expect(singular.roll).toBe(0);
    expect(Number.isFinite(singular.pitch)).toBe(true);
  });

  it('extracts translation and falls back safely for short, NaN, or zero-Z matrices', () => {
    const mat = composeColumnMajorMatrix(0, 0, 0, 4.5, -2.25, -52);
    expect(matrixToTranslation(mat)).toEqual({ x: 4.5, y: -2.25, z: -52 });

    expect(matrixToTranslation([1, 2, 3])).toEqual({ x: 0, y: 0, z: -40 });
    const zeroZ = composeColumnMajorMatrix(0, 0, 0, Number.NaN, 3, 0);
    expect(matrixToTranslation(zeroZ)).toEqual({ x: 0, y: 3, z: -40 });
  });
});

describe('head rotation mapping and angle wrapping', () => {
  it('wraps degree deltas cleanly into [-180, 180) without -0', () => {
    expect(wrapAngleDeltaDeg(0)).toBe(0);
    expect(Object.is(wrapAngleDeltaDeg(-0), 0)).toBe(true);
    expect(wrapAngleDeltaDeg(190)).toBeCloseTo(-170, 6);
    expect(wrapAngleDeltaDeg(-195)).toBeCloseTo(165, 6);
    expect(wrapAngleDeltaDeg(180)).toBe(-180);
    expect(wrapAngleDeltaDeg(Number.NaN)).toBe(0);
  });

  it('maps webcam and iPhone head angles with proper mirror polarity and ±30 clamp', () => {
    const zero = { yaw: 0, pitch: 0, roll: 0 };

    const webMirror = mapWebcamHeadAngles({ yaw: -10, pitch: -8, roll: 10 }, zero, 1, true);
    const webDirect = mapWebcamHeadAngles({ yaw: -10, pitch: -8, roll: 10 }, zero, 1, false);
    expect(webMirror.yawDeg).toBeGreaterThan(0);
    expect(webDirect.yawDeg).toBeCloseTo(-webMirror.yawDeg, 6);
    expect(webMirror.pitchDeg).toBeGreaterThan(0);
    expect(webDirect.pitchDeg).toBeCloseTo(webMirror.pitchDeg, 6);
    expect(webMirror.rollDeg).toBeGreaterThan(0);
    expect(webDirect.rollDeg).toBeCloseTo(-webMirror.rollDeg, 6);

    const iosMirror = mapIphoneHeadAngles({ yaw: 12, pitch: -9, roll: -10 }, zero, 1, true);
    const iosDirect = mapIphoneHeadAngles({ yaw: 12, pitch: -9, roll: -10 }, zero, 1, false);
    expect(iosMirror.yawDeg).toBeGreaterThan(0);
    expect(iosDirect.yawDeg).toBeCloseTo(-iosMirror.yawDeg, 6);
    expect(iosMirror.pitchDeg).toBeGreaterThan(0);
    expect(iosMirror.rollDeg).toBeGreaterThan(0);
    expect(iosDirect.rollDeg).toBeCloseTo(-iosMirror.rollDeg, 6);

    // Crossing ±180 deg boundary stays continuous
    const wrap = mapIphoneHeadAngles(
      { yaw: -178, pitch: 0, roll: 0 },
      { yaw: 179, pitch: 0, roll: 0 },
      1,
      true
    );
    expect(wrap.yawDeg).toBeCloseTo(3 * 1.05, 5);

    const sat = mapWebcamHeadAngles({ yaw: -90, pitch: -90, roll: 90 }, zero, 2, true);
    expect(sat.yawDeg).toBe(30);
    expect(sat.pitchDeg).toBe(30);
    expect(sat.rollDeg).toBe(30);
  });
});

describe('6DoF body position mapping', () => {
  it('applies mirror signs, deadzones, log-depth invariance, and yaw damping for webcam', () => {
    const cal = { posX: 0, posY: 0, posZ: -40 };
    expect(mapWebcamBodyPosition({ x: 0.2, y: 0.2, z: -40.2 }, cal, 1, true)).toEqual({
      posX: 0,
      posY: 0,
      posZ: 0,
    });

    const rightMirror = mapWebcamBodyPosition({ x: -8, y: 6, z: -30 }, cal, 1, true, 0);
    const rightDirect = mapWebcamBodyPosition({ x: -8, y: 6, z: -30 }, cal, 1, false, 0);
    expect(rightMirror.posX).toBeGreaterThan(0);
    expect(rightDirect.posX).toBeCloseTo(-rightMirror.posX, 6);
    expect(rightMirror.posY).toBeGreaterThan(0);
    expect(rightMirror.posZ).toBeGreaterThan(0);

    // Large yaw dampens PnP Z drift
    const damped = mapWebcamBodyPosition({ x: 0, y: 0, z: -30 }, cal, 1, true, 28);
    expect(damped.posZ).toBeLessThan(rightMirror.posZ);

    // Distance-proportional motion yields identical normalized response
    const far = mapWebcamBodyPosition(
      { x: -16, y: 0, z: -80 },
      { posX: 0, posY: 0, posZ: -80 },
      1,
      true,
      0
    );
    expect(far.posX).toBeCloseTo(rightMirror.posX, 6);
  });

  it('maps iPhone VTS 3D translation with mirror flip, deadzone, and non-finite guards', () => {
    const cal = { posX: 1, posY: 2, posZ: 10 };
    expect(mapIphoneBodyPosition({ x: 1.1, y: 2.1, z: 10.1 }, cal, 1, true)).toEqual({
      posX: 0,
      posY: 0,
      posZ: 0,
    });

    const shiftedM = mapIphoneBodyPosition({ x: -3, y: 5, z: 6 }, cal, 1, true);
    const shiftedD = mapIphoneBodyPosition({ x: -3, y: 5, z: 6 }, cal, 1, false);
    expect(shiftedM.posX).toBeGreaterThan(0);
    expect(shiftedD.posX).toBeCloseTo(-shiftedM.posX, 6);
    expect(shiftedM.posY).toBeGreaterThan(0);
    expect(shiftedM.posZ).toBeGreaterThan(0);

    expect(
      mapIphoneBodyPosition({ x: Number.NaN, y: Number.POSITIVE_INFINITY, z: 10 }, cal, 1, true)
    ).toEqual({ posX: 0, posY: 0, posZ: 0 });
  });
});

describe('iPhone 3D eye gaze, blink freeze, and unilateral wink follow', () => {
  it('detects live pitch/yaw eye vectors and ignores zero or roll-only payloads', () => {
    expect(hasNonZeroEyeVector(null)).toBe(false);
    expect(hasNonZeroEyeVector({ x: 0, y: 0, z: 15 })).toBe(false);
    expect(hasNonZeroEyeVector({ x: 0, y: 0.5, z: 0 })).toBe(true);
    expect(hasNonZeroEyeVector({ x: -0.2, y: 0, z: 0 })).toBe(true);
  });

  it('maps 3D gaze, clamps vergence, freezes bilateral blinks, and follows open eye on winks', () => {
    const rightLook = mapIphoneEyeGaze({
      eyeLeft: { x: -9, y: 11, z: 0 },
      eyeRight: { x: -9, y: 11, z: 0 },
      use3DEye: true,
      blendShapes: {},
      calibration: ZERO_EYE_CAL,
      eyeSensitivity: 1,
      mirror: true,
      lastOpenVtsL: null,
      lastOpenVtsR: null,
    });
    expect(rightLook.gazeX).toBeCloseTo(0.5, 5);
    expect(rightLook.gazeY).toBeCloseTo(0.5, 5);
    expect(rightLook.diffX).toBe(0);

    // Cross-eye convergence clamps diffX to -0.5; divergence clamps to +0.2
    const crossEye = mapIphoneEyeGaze({
      eyeLeft: { x: 0, y: -22, z: 0 },
      eyeRight: { x: 0, y: 22, z: 0 },
      use3DEye: true,
      blendShapes: {},
      calibration: ZERO_EYE_CAL,
      eyeSensitivity: 1,
      mirror: true,
      lastOpenVtsL: null,
      lastOpenVtsR: null,
    });
    expect(crossEye.diffX).toBeCloseTo(-0.5, 5);

    // Bilateral blink freezes at last open gaze
    const blinkHold = mapIphoneEyeGaze({
      eyeLeft: { x: 18, y: -22, z: 0 },
      eyeRight: { x: 18, y: -22, z: 0 },
      use3DEye: true,
      blendShapes: { eyeBlinkLeft: 0.8, eyeBlinkRight: 0.8 },
      calibration: ZERO_EYE_CAL,
      eyeSensitivity: 1,
      mirror: true,
      lastOpenVtsL: { x: 0.4, y: 0.2 },
      lastOpenVtsR: { x: 0.4, y: 0.2 },
    });
    expect(blinkHold.freezeL).toBe(1);
    expect(blinkHold.freezeR).toBe(1);
    expect(blinkHold.gazeX).toBeCloseTo(0.4, 5);
    expect(blinkHold.gazeY).toBeCloseTo(0.2, 5);

    // Unilateral left wink follows live open right eye
    const wink = mapIphoneEyeGaze({
      eyeLeft: { x: 18, y: -22, z: 0 },
      eyeRight: { x: 0, y: 11, z: 0 },
      use3DEye: true,
      blendShapes: { eyeBlinkLeft: 0.9, eyeBlinkRight: 0 },
      calibration: ZERO_EYE_CAL,
      eyeSensitivity: 1,
      mirror: true,
      lastOpenVtsL: { x: 0, y: 0 },
      lastOpenVtsR: { x: 0, y: 0 },
    });
    expect(wink.gazeX).toBeCloseTo(0.5, 5);
    expect(wink.diffX).toBeCloseTo(0, 5);
  });

  it('falls back to eyeLook blendshapes when 3D eye vectors are unavailable', () => {
    const bsLook = mapIphoneEyeGaze({
      use3DEye: false,
      blendShapes: {
        eyeLookOutLeft: 0.5,
        eyeLookInRight: 0.5,
        eyeLookUpLeft: 0.4,
        eyeLookUpRight: 0.4,
      },
      calibration: ZERO_EYE_CAL,
      eyeSensitivity: 1,
      mirror: true,
      lastOpenVtsL: null,
      lastOpenVtsR: null,
    });
    expect(bsLook.gazeX).toBeGreaterThan(0.5);
    expect(bsLook.gazeY).toBeCloseTo(0.5, 5);
  });
});

describe('ARKit mouth, jaw, cheek, and eye-smile mapping', () => {
  it('suppresses closed-smile jaw opening via mouthClose and honors profile deadzones', () => {
    const sealed = computeArkitMouthCheekParams({
      profile: 'webcam',
      blendShapes: { jawOpen: 0.18, mouthClose: 0.35 },
      calibratedJawOpen: 0,
      mouthSensitivity: 1,
      mirror: true,
    });
    expect(sealed.mouthOpenY).toBe(0);

    const open = computeArkitMouthCheekParams({
      profile: 'iphone',
      blendShapes: { jawOpen: 0.5, mouthClose: 0 },
      calibratedJawOpen: 0,
      mouthSensitivity: 1,
      mirror: true,
    });
    expect(open.mouthOpenY).toBeGreaterThan(0.5);
  });

  it('prevents stretch/dimple from weakening frowns and mirrors lateral/eye-smile sides per source', () => {
    const frownOnly = computeArkitMouthCheekParams({
      profile: 'webcam',
      blendShapes: { mouthFrownLeft: 0.8, mouthFrownRight: 0.8 },
      calibratedJawOpen: 0,
      mouthSensitivity: 1,
      mirror: true,
    });
    const frownWithStretch = computeArkitMouthCheekParams({
      profile: 'webcam',
      blendShapes: {
        mouthFrownLeft: 0.8,
        mouthFrownRight: 0.8,
        mouthStretchLeft: 0.9,
        mouthStretchRight: 0.9,
      },
      calibratedJawOpen: 0,
      mouthSensitivity: 1,
      mirror: true,
    });
    expect(frownWithStretch.mouthForm).toBeCloseTo(frownOnly.mouthForm, 6);

    // MediaPipe (anatomical): mirror=true routes mouthSmileRight -> eyeLSmile
    const webAsym = computeArkitMouthCheekParams({
      profile: 'webcam',
      blendShapes: { mouthSmileRight: 0.8, mouthRight: 0.5, jawRight: 0.4, cheekPuff: 0.5 },
      calibratedJawOpen: 0,
      mouthSensitivity: 1,
      mirror: true,
    });
    expect(webAsym.eyeLSmile).toBeGreaterThan(webAsym.eyeRSmile);
    expect(webAsym.mouthX).toBeGreaterThan(0);
    expect(webAsym.cheekPuff).toBeGreaterThan(0.5);

    // VTS iOS (image-side swapped): mirror=true routes mouthSmileLeft -> eyeLSmile and mouthLeft -> +mouthX
    const iosAsym = computeArkitMouthCheekParams({
      profile: 'iphone',
      blendShapes: { mouthSmileLeft: 0.8, mouthLeft: 0.5, jawLeft: 0.4 },
      calibratedJawOpen: 0,
      mouthSensitivity: 1,
      mirror: true,
    });
    expect(iosAsym.eyeLSmile).toBeGreaterThan(iosAsym.eyeRSmile);
    expect(iosAsym.mouthX).toBeGreaterThan(0);
  });
});

describe('IPhoneVtsTracker end-to-end step and neutral calibration', () => {
  it('outputs 6DoF, VBridger fine mouth, tongue, anatomical blink telemetry, and mid-blink safe calibration', () => {
    const tracker = new IPhoneVtsTracker();
    const cfg = createDefaultTrackingConfig({ mirror: true, smoothing: 0 });
    const now = performance.now();

    // Seed internal live packet & connected state
    tracker.status = { connected: true, pps: 60, lastError: null };
    tracker.lastPacketMs = now;
    tracker.latestPacket = {
      timestamp: now,
      hotkey: -1,
      faceFound: true,
      rotation: { x: 10, y: -5, z: -4 },
      position: { x: -2, y: 1.5, z: -3 },
      eyeLeft: { x: -4, y: 8, z: 0 },
      eyeRight: { x: -4, y: 8, z: 0 },
      blendShapes: {
        jawOpen: 0.4,
        eyeBlinkLeft: 0.85,
        eyeBlinkRight: 0.05,
        tongueOut: 0.7,
        mouthPressLeft: 0.6,
        mouthPressRight: 0.6,
      },
      pps: 60,
    };

    const first = tracker.step(cfg);
    expect(first.params).not.toBeNull();
    expect(first.params.ParamAngleX).toBeGreaterThan(0);
    expect(first.params.ParamBodyPosZ).toBeGreaterThan(0);
    expect(first.params.ParamMouthTongueOut).toBeGreaterThan(0);
    expect(first.params.ParamMouthPress).toBeGreaterThan(0);
    // Telemetry maps VTS image-side blink to anatomical L/R
    expect(first.telemetry.eyeBlinkL).toBeCloseTo(0.05, 5);
    expect(first.telemetry.eyeBlinkR).toBeCloseTo(0.85, 5);

    // Calibrate mid-wink: eyeLeftPitch/Yaw should remain anchored at 0 (not the occluded blink reading)
    tracker.calibrateNeutral();
    expect(tracker.calibration.eyeLeftPitch).toBe(0);
    expect(tracker.calibration.eyeLeftYaw).toBe(0);
    expect(tracker.calibration.yaw).toBe(10);
  });
});
