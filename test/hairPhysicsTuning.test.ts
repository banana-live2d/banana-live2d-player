import assert from 'node:assert/strict';
import { test } from 'vitest';
import { Live2DPhysicsEngine } from '../src/engine/physics.ts';
import { createDefaultParams, type PhysicsConfig } from '../src/types/live2d.ts';

const cfg: PhysicsConfig = {
  enabled: true,
  hairStiffness: 1,
  hairDamping: 0.72,
  eyeJellyIntensity: 1.15,
  clothIntensity: 1.15,
  earBounce: 1.1,
  bustIntensity: 1,
  bustSoftness: 1,
  breathEnabled: false,
  breathSpeed: 1,
  breathAmp: 1,
  autoBlink: false,
  blinkInterval: 3.4,
  ledPulse: false,
};

function run(tuning: { damping: number; impulse: number } | undefined | 'none') {
  const eng = new Live2DPhysicsEngine();
  if (tuning !== 'none') eng.setHairTuning(tuning);
  const side: number[] = [];
  const back: number[] = [];
  for (let i = 0; i < 240; i++) {
    const x = i < 30 ? 0 : i < 36 ? (30 * (i - 30)) / 6 : 30;
    const out = eng.update(
      1 / 60,
      { ...createDefaultParams(), ParamAngleX: x, ParamBodyAngleX: x / 3 },
      cfg,
      false
    );
    side.push(out.ParamHairSide2);
    back.push(out.ParamHairBack2);
  }
  return { side, back };
}

test('setHairTuning(undefined) and { damping: 1, impulse: 1 } match the shared defaults', () => {
  const ref = run('none');
  assert.deepEqual(run(undefined), ref);
  assert.deepEqual(run({ damping: 1, impulse: 1 }), ref);
});

test('higher hair damping and lower impulse keep the tips off the clamp and settle sooner', () => {
  const ref = run('none');
  const tuned = run({ damping: 1.6, impulse: 0.75 });
  const peak = (a: number[]) => Math.max(...a.map(Math.abs));
  // Outputs ease into +-1.25 (softLimit) above a 0.75 knee: a snap turn drives the baseline tips
  // deep into that soft zone.
  assert.ok(peak(ref.side) >= 1.05, 'baseline side tips reach the soft limit on a snap turn');
  assert.ok(peak(tuned.side) < 1.0 && peak(tuned.back) < 1.0);
  const swing = (a: number[]) => Math.max(...a.slice(156)) - Math.min(...a.slice(156));
  assert.ok(swing(tuned.side) < swing(ref.side) * 0.5);
  assert.ok(swing(tuned.back) < swing(ref.back) * 0.6);
  assert.ok(Math.max(...tuned.side.slice(36, 156)) > 0.1);
});
