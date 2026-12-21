export interface EyeGazeRawInput {
  blinkL: number;
  blinkR: number;
  wideL: number;
  wideR: number;
  lookOutL: number;
  lookInL: number;
  lookOutR: number;
  lookInR: number;
  lookUp: number;
  lookDown: number;
  lookDownL?: number;
  lookDownR?: number;
  eyeSensitivity: number;
  mirror: boolean;
  petMode: boolean;
  calibrationGazeX?: number;
  calibrationGazeY?: number;
  calibrationBlink?: number;
  calibrationBlinkL?: number;
  calibrationBlinkR?: number;
}

export interface EyeGazeOutput {
  eyeLOpen: number;
  eyeROpen: number;
  gazeX: number;
  gazeY: number;
  rawGazeX: number;
  rawGazeY: number;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo <= 0 && hi >= 0 ? 0 : lo;
  return Math.max(lo, Math.min(hi, v));
}

function finiteOr(v: number | undefined, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function remapDeadzone(value: number, floor: number, ceil: number): number {
  if (value <= floor) return 0;
  if (ceil <= floor) return 1;
  return clamp((value - floor) / (ceil - floor), 0, 1);
}

function applySoftDeadzone(value: number, deadzone: number, innerSlope = 0.14): number {
  const abs = Math.abs(value);
  const sign = value < 0 ? -1 : 1;
  if (abs <= deadzone) {
    return value * innerSlope;
  }
  const innerEnd = deadzone * innerSlope;
  const excess = (abs - deadzone) / Math.max(0.001, 1 - deadzone);
  return sign * clamp(innerEnd + excess * (1 - innerEnd), 0, 1);
}

/**
 * Compute Live2D eye-open and pupil gaze parameters from raw ARKit blendshapes.
 * In `petMode`, applies per-eye downward-gaze blink deadzone compensation,
 * smart symmetric blink alignment (keeping intentional single-eye winks intact),
 * and soft gaze centering so looking down-right at a desktop pet stays natural.
 */
export function computeEyeAndGazeParams(input: EyeGazeRawInput): EyeGazeOutput {
  // rawGazeX is positive when the user looks toward their anatomical right (screen right);
  // ParamEyeBallX > 0 moves the avatar's pupils toward screen right.
  const gazeXSign = input.mirror ? 1 : -1;
  const eyeSens = finiteOr(input.eyeSensitivity, 1);
  const blinkL = finiteOr(input.blinkL, 0);
  const blinkR = finiteOr(input.blinkR, 0);
  const wideL = finiteOr(input.wideL, 0);
  const wideR = finiteOr(input.wideR, 0);
  const lookOutL = finiteOr(input.lookOutL, 0);
  const lookInL = finiteOr(input.lookInL, 0);
  const lookOutR = finiteOr(input.lookOutR, 0);
  const lookInR = finiteOr(input.lookInR, 0);
  const lookUp = finiteOr(input.lookUp, 0);
  const lookDown = finiteOr(input.lookDown, 0);

  const rawGazeX = (lookOutR - lookInR + (lookInL - lookOutL)) * 0.95;
  const rawGazeY = (lookUp - lookDown) * 1.35;

  if (!input.petMode) {
    const rawEyeOpenL = clamp(1 - blinkL * 1.38 * eyeSens + wideL * 0.42, 0, 1.25);
    const rawEyeOpenR = clamp(1 - blinkR * 1.38 * eyeSens + wideR * 0.42, 0, 1.25);
    return {
      eyeLOpen: input.mirror ? rawEyeOpenR : rawEyeOpenL,
      eyeROpen: input.mirror ? rawEyeOpenL : rawEyeOpenR,
      gazeX: clamp(rawGazeX * eyeSens * gazeXSign, -1, 1),
      gazeY: clamp(rawGazeY * eyeSens, -1, 1),
      rawGazeX,
      rawGazeY,
    };
  }

  // Pet mode: per-eye lookDown & calibration floor so asymmetric camera angle doesn't skew L vs R
  const lookDownL = finiteOr(input.lookDownL, lookDown);
  const lookDownR = finiteOr(input.lookDownR, lookDown);
  const calBlinkL = clamp(input.calibrationBlinkL ?? input.calibrationBlink ?? 0, 0, 0.28);
  const calBlinkR = clamp(input.calibrationBlinkR ?? input.calibrationBlink ?? 0, 0, 0.28);

  const blinkFloorL = clamp(0.16 + lookDownL * 0.2 + calBlinkL * 0.35, 0.16, 0.36);
  const blinkFloorR = clamp(0.16 + lookDownR * 0.2 + calBlinkR * 0.35, 0.16, 0.36);
  const blinkCeil = 0.58;

  let adjBlinkL = remapDeadzone(blinkL, blinkFloorL, blinkCeil);
  let adjBlinkR = remapDeadzone(blinkR, blinkFloorR, blinkCeil);

  // Align L/R blink granularity smoothly during normal blinks & open states while preserving winks
  const diff = Math.abs(adjBlinkL - adjBlinkR);
  const syncStrength = 1 - clamp((diff - 0.22) / 0.24, 0, 1); // 1 when diff <= 0.22, 0 when diff >= 0.46 (wink)
  if (syncStrength > 0) {
    const minB = Math.min(adjBlinkL, adjBlinkR);
    const maxB = Math.max(adjBlinkL, adjBlinkR);
    // Favor wide-open when relaxed (minB near 0 & maxB mild), and crisp full closure when blinking
    const closeBias = clamp((maxB - 0.22) / 0.35, 0, 1);
    const targetBlink = lerp(minB, maxB, closeBias);
    adjBlinkL = lerp(adjBlinkL, targetBlink, syncStrength);
    adjBlinkR = lerp(adjBlinkR, targetBlink, syncStrength);
  }

  const rawEyeOpenL = clamp(1 - adjBlinkL * 1.15 * eyeSens + wideL * 0.34, 0, 1.2);
  const rawEyeOpenR = clamp(1 - adjBlinkR * 1.15 * eyeSens + wideR * 0.34, 0, 1.2);

  // Gaze centering: lift default top-webcam downward pitch unless user explicitly calibrated posture
  const centeredGazeX =
    input.calibrationGazeX !== undefined && Number.isFinite(input.calibrationGazeX)
      ? rawGazeX - input.calibrationGazeX
      : rawGazeX;
  const centeredGazeY =
    input.calibrationGazeY !== undefined && Number.isFinite(input.calibrationGazeY)
      ? rawGazeY - input.calibrationGazeY
      : rawGazeY + 0.36;

  const gazeX = clamp(
    applySoftDeadzone(clamp(centeredGazeX * 0.85 * eyeSens, -1, 1), 0.24) * gazeXSign,
    -1,
    1
  );
  const gazeY = clamp(applySoftDeadzone(clamp(centeredGazeY * 0.82 * eyeSens, -1, 1), 0.24), -1, 1);

  return {
    eyeLOpen: input.mirror ? rawEyeOpenR : rawEyeOpenL,
    eyeROpen: input.mirror ? rawEyeOpenL : rawEyeOpenR,
    gazeX,
    gazeY,
    rawGazeX,
    rawGazeY,
  };
}
