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

/** NaN and infinities give 0, or `lo` where 0 is out of range. */
function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Number.isFinite(v) ? v : hi < 0 ? lo : 0));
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

// A desktop pet sits low on the screen and the camera above it, so watching the pet reads as
// looking down by about this much. It is the resting gaze until the user calibrates one.
const PET_REST_GAZE_Y = -0.36;

/** Pet-mode gaze on one axis: measured from the resting gaze, with small glances toned down. */
function petGaze(raw: number, rest: number, gain: number, sensitivity: number): number {
  return applySoftDeadzone(clamp((raw - rest) * gain * sensitivity, -1, 1), 0.24);
}

/**
 * Compute Live2D eye-open and pupil gaze parameters from raw ARKit blendshapes.
 * In `petMode`, applies per-eye downward-gaze blink deadzone compensation,
 * smart symmetric blink alignment (keeping intentional single-eye winks intact),
 * and soft gaze centering so looking down-right at a desktop pet stays natural.
 */
export function computeEyeAndGazeParams(input: EyeGazeRawInput): EyeGazeOutput {
  // The raw gaze grows toward the user's own right. An avatar that mirrors the user looks to that
  // side of the screen too, a facing one to the other.
  const towardScreenRight = input.mirror ? 1 : -1;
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
      gazeX: clamp(rawGazeX * eyeSens, -1, 1) * towardScreenRight,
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

  const restX = finiteOr(input.calibrationGazeX, 0);
  const restY = finiteOr(input.calibrationGazeY, PET_REST_GAZE_Y);

  return {
    eyeLOpen: input.mirror ? rawEyeOpenR : rawEyeOpenL,
    eyeROpen: input.mirror ? rawEyeOpenL : rawEyeOpenR,
    gazeX: petGaze(rawGazeX, restX, 0.85, eyeSens) * towardScreenRight,
    gazeY: petGaze(rawGazeY, restY, 0.82, eyeSens),
    rawGazeX,
    rawGazeY,
  };
}
