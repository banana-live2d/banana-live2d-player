export type ArkitTrackerProfile = 'webcam' | 'iphone';

export interface ArkitMouthCheekInput {
  profile: ArkitTrackerProfile;
  blendShapes: Readonly<Record<string, number>>;
  calibratedJawOpen: number;
  mouthSensitivity: number;
  mirror: boolean;
}

export interface ArkitMouthCheekOutput {
  mouthOpenY: number;
  mouthForm: number;
  mouthFunnel: number;
  mouthPucker: number;
  mouthX: number;
  cheekPuff: number;
  cheek: number;
  eyeLSmile: number;
  eyeRSmile: number;
}

interface JawSpec {
  readonly baselineWeight: number;
  readonly sealWeight: number;
  readonly floor: number;
  readonly gain: number;
}

interface LipSpec {
  readonly formOffset: number;
  readonly smileWeight: number;
  readonly frownWeight: number;
  readonly puckerDrag: number;
  readonly stretchFloor: number;
  readonly stretchWeight: number;
  readonly dimpleFloor: number;
  readonly dimpleWeight: number;
  readonly funnelGain: number;
  readonly puckerGain: number;
  readonly mouthShiftGain: number;
  readonly jawShiftFloor: number;
  readonly jawShiftGain: number;
}

interface CheekSpec {
  readonly puffGain: number;
  readonly smileTint: number;
  readonly puffTint: number;
  readonly squintTint: number;
  readonly ceiling: number;
}

interface EyeSmileSpec {
  readonly mouthWeight: number;
  readonly squintWeight: number;
  readonly cheekWeight: number;
  readonly scale: number;
  readonly ceiling: number;
}

interface SourceProfile {
  /** True when Left/Right blendshape names follow mirrored camera image sides (VTS iOS). */
  readonly swappedImageSides: boolean;
  readonly jaw: JawSpec;
  readonly lips: LipSpec;
  readonly cheeks: CheekSpec;
  readonly eyeSmile: EyeSmileSpec;
}

const PROFILES: Readonly<Record<ArkitTrackerProfile, SourceProfile>> = {
  webcam: {
    swappedImageSides: false,
    jaw: { baselineWeight: 0.5, sealWeight: 0.45, floor: 0.04, gain: 1.85 },
    lips: {
      formOffset: 0,
      smileWeight: 1.4,
      frownWeight: 1.15,
      puckerDrag: 0.55,
      stretchFloor: 0.06,
      stretchWeight: 0.32,
      dimpleFloor: 0.12,
      dimpleWeight: 0.16,
      funnelGain: 1.55,
      puckerGain: 1.45,
      mouthShiftGain: 1.5,
      jawShiftFloor: 0.04,
      jawShiftGain: 0.65,
    },
    cheeks: { puffGain: 1.5, smileTint: 0.72, puffTint: 0.35, squintTint: 0.28, ceiling: 1 },
    eyeSmile: { mouthWeight: 0.72, squintWeight: 0.65, cheekWeight: 0.18, scale: 1, ceiling: 1 },
  },
  iphone: {
    swappedImageSides: true,
    jaw: { baselineWeight: 0.6, sealWeight: 0.45, floor: 0.055, gain: 1.65 },
    lips: {
      formOffset: 0.12,
      smileWeight: 1.25,
      frownWeight: 1.05,
      puckerDrag: 0.5,
      stretchFloor: 0.03,
      stretchWeight: 0.38,
      dimpleFloor: 0.04,
      dimpleWeight: 0.24,
      funnelGain: 1.4,
      puckerGain: 1.35,
      mouthShiftGain: 1.1,
      jawShiftFloor: 0.02,
      jawShiftGain: 0.55,
    },
    cheeks: { puffGain: 1.4, smileTint: 0.45, puffTint: 0.35, squintTint: 0.28, ceiling: 0.85 },
    eyeSmile: {
      mouthWeight: 0.45,
      squintWeight: 0.4,
      cheekWeight: 0.22,
      scale: 0.85,
      ceiling: 0.65,
    },
  },
};

const BASE_CHEEK_FLUSH = 0.2;

function bound(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function cleanSignedZero(value: number): number {
  return value === 0 ? 0 : value;
}

function unitValue(shapes: Readonly<Record<string, number>>, key: string): number {
  const raw = shapes[key];
  return typeof raw === 'number' && Number.isFinite(raw) ? bound(raw, 0, 1) : 0;
}

function bilateralPair(
  shapes: Readonly<Record<string, number>>,
  stem: string
): readonly [number, number] {
  return [unitValue(shapes, `${stem}Left`), unitValue(shapes, `${stem}Right`)];
}

function rampAbove(value: number, floor: number): number {
  if (value <= floor) return 0;
  return bound((value - floor) / (1 - floor), 0, 1);
}

function solveJaw(
  shapes: Readonly<Record<string, number>>,
  baseline: number,
  gainMult: number,
  spec: JawSpec
): number {
  const netOpen =
    unitValue(shapes, 'jawOpen') -
    baseline * spec.baselineWeight -
    unitValue(shapes, 'mouthClose') * spec.sealWeight;
  if (netOpen <= spec.floor) return 0;
  return bound((netOpen - spec.floor) * spec.gain * gainMult, 0, 1);
}

function solveLips(
  shapes: Readonly<Record<string, number>>,
  smilePair: readonly [number, number],
  gainMult: number,
  lateralSign: 1 | -1,
  swappedSides: boolean,
  spec: LipSpec
): { mouthForm: number; mouthFunnel: number; mouthPucker: number; mouthX: number } {
  const [frownL, frownR] = bilateralPair(shapes, 'mouthFrown');
  const [stretchL, stretchR] = bilateralPair(shapes, 'mouthStretch');
  const [dimpleL, dimpleR] = bilateralPair(shapes, 'mouthDimple');
  const [mouthL, mouthR] = bilateralPair(shapes, 'mouth');
  const [jawL, jawR] = bilateralPair(shapes, 'jaw');

  const meanSmile = (smilePair[0] + smilePair[1]) * 0.5;
  const meanFrown = (frownL + frownR) * 0.5;
  const meanStretch =
    (rampAbove(stretchL, spec.stretchFloor) + rampAbove(stretchR, spec.stretchFloor)) * 0.5;
  const meanDimple =
    (rampAbove(dimpleL, spec.dimpleFloor) + rampAbove(dimpleR, spec.dimpleFloor)) * 0.5;

  const mouthFunnel = bound(unitValue(shapes, 'mouthFunnel') * spec.funnelGain * gainMult, 0, 1);
  const mouthPucker = bound(unitValue(shapes, 'mouthPucker') * spec.puckerGain * gainMult, 0, 1);

  const widenGate = 1 - bound(meanFrown * 1.4 + mouthPucker * 0.6, 0, 1);
  const rawForm =
    spec.formOffset +
    meanSmile * spec.smileWeight +
    (meanStretch * spec.stretchWeight + meanDimple * spec.dimpleWeight) * widenGate -
    meanFrown * spec.frownWeight -
    mouthPucker * spec.puckerDrag;

  const sideSign = swappedSides ? 1 : -1;
  const mouthShift = (mouthL - mouthR) * sideSign;
  const jawShift =
    (rampAbove(jawL, spec.jawShiftFloor) - rampAbove(jawR, spec.jawShiftFloor)) * sideSign;
  const rawLateral =
    (mouthShift * spec.mouthShiftGain + jawShift * spec.jawShiftGain) * lateralSign;

  return {
    mouthForm: cleanSignedZero(bound(rawForm, -1, 1)),
    mouthFunnel,
    mouthPucker,
    mouthX: cleanSignedZero(bound(rawLateral, -1, 1)),
  };
}

function solveCheeksAndEyeSmile(
  shapes: Readonly<Record<string, number>>,
  smilePair: readonly [number, number],
  mapLeftToAvatarL: boolean,
  cheekSpec: CheekSpec,
  eyeSpec: EyeSmileSpec
): { cheekPuff: number; cheek: number; eyeLSmile: number; eyeRSmile: number } {
  const [cheekSqL, cheekSqR] = bilateralPair(shapes, 'cheekSquint');
  const [eyeSqL, eyeSqR] = bilateralPair(shapes, 'eyeSquint');

  const meanSmile = (smilePair[0] + smilePair[1]) * 0.5;
  const meanCheekSquint = (cheekSqL + cheekSqR) * 0.5;
  const cheekPuff = bound(unitValue(shapes, 'cheekPuff') * cheekSpec.puffGain, 0, 1);
  const cheek = bound(
    BASE_CHEEK_FLUSH +
      meanSmile * cheekSpec.smileTint +
      cheekPuff * cheekSpec.puffTint +
      meanCheekSquint * cheekSpec.squintTint,
    0,
    cheekSpec.ceiling
  );

  const leftScore = bound(
    (smilePair[0] * eyeSpec.mouthWeight +
      eyeSqL * eyeSpec.squintWeight +
      cheekSqL * eyeSpec.cheekWeight) *
      eyeSpec.scale,
    0,
    eyeSpec.ceiling
  );
  const rightScore = bound(
    (smilePair[1] * eyeSpec.mouthWeight +
      eyeSqR * eyeSpec.squintWeight +
      cheekSqR * eyeSpec.cheekWeight) *
      eyeSpec.scale,
    0,
    eyeSpec.ceiling
  );

  return {
    cheekPuff,
    cheek,
    eyeLSmile: mapLeftToAvatarL ? leftScore : rightScore,
    eyeRSmile: mapLeftToAvatarL ? rightScore : leftScore,
  };
}

/**
 * Projects ARKit mouth, jaw, cheek, and eye-smile blendshapes onto Live2D parameters
 * for both MediaPipe webcam (`webcam`) and VTube Studio iOS (`iphone`) profiles.
 */
export function computeArkitMouthCheekParams(input: ArkitMouthCheekInput): ArkitMouthCheekOutput {
  const spec = PROFILES[input.profile === 'iphone' ? 'iphone' : 'webcam'];
  const shapes = input.blendShapes;
  const gainMult =
    Number.isFinite(input.mouthSensitivity) && input.mouthSensitivity > 0
      ? input.mouthSensitivity
      : input.mouthSensitivity === 0
        ? 0
        : 1;
  const baselineJaw = Number.isFinite(input.calibratedJawOpen)
    ? bound(input.calibratedJawOpen, 0, 1)
    : 0;
  const lateralSign: 1 | -1 = input.mirror ? 1 : -1;
  const smilePair = bilateralPair(shapes, 'mouthSmile');

  const mouthOpenY = solveJaw(shapes, baselineJaw, gainMult, spec.jaw);
  const lips = solveLips(
    shapes,
    smilePair,
    gainMult,
    lateralSign,
    spec.swappedImageSides,
    spec.lips
  );
  const mapLeftToAvatarL = spec.swappedImageSides === input.mirror;
  const cheeks = solveCheeksAndEyeSmile(
    shapes,
    smilePair,
    mapLeftToAvatarL,
    spec.cheeks,
    spec.eyeSmile
  );

  return {
    mouthOpenY,
    mouthForm: lips.mouthForm,
    mouthFunnel: lips.mouthFunnel,
    mouthPucker: lips.mouthPucker,
    mouthX: lips.mouthX,
    cheekPuff: cheeks.cheekPuff,
    cheek: cheeks.cheek,
    eyeLSmile: cheeks.eyeLSmile,
    eyeRSmile: cheeks.eyeRSmile,
  };
}
