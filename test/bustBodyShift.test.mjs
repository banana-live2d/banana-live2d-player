import { test } from 'vitest';
import assert from 'node:assert/strict';
import { Live2DPhysicsEngine } from '../src/engine/physics.ts';
import { createDefaultParams } from '../src/types/live2d.ts';

const config = {
  enabled: true,
  hairStiffness: 1,
  hairDamping: 1,
  eyeJellyIntensity: 1,
  clothIntensity: 1,
  earBounce: 1,
  bustIntensity: 1,
  bustSoftness: 1,
  breathEnabled: false,
  breathSpeed: 1,
  breathAmp: 1,
  autoBlink: false,
  blinkInterval: 4,
  ledPulse: false,
};

/** Runs the engine with the body moved by `shift` over a quarter second and returns the largest bust swing seen. */
function bustSwing(shift) {
  const engine = new Live2DPhysicsEngine();
  const params = createDefaultParams();
  let peakX = 0,
    peakY = 0;
  for (let frame = 0; frame < 90; frame++) {
    const t = Math.min(1, frame / 15);
    for (const [name, amount] of Object.entries(shift)) params[name] = amount * t;
    const out = engine.update(1 / 60, params, config, false);
    assert.ok(Number.isFinite(out.ParamBustX) && Number.isFinite(out.ParamBustY));
    if (Math.abs(out.ParamBustX) > Math.abs(peakX)) peakX = out.ParamBustX;
    if (Math.abs(out.ParamBustY) > Math.abs(peakY)) peakY = out.ParamBustY;
  }
  return { peakX, peakY };
}

test('a body that stays put leaves the bust alone', () => {
  const still = bustSwing({});
  assert.ok(Math.abs(still.peakX) < 1e-6 && Math.abs(still.peakY) < 1e-6, JSON.stringify(still));
});

test('shifting sideways swings the bust the other way; opposite shifts mirror', () => {
  const right = bustSwing({ ParamBodyPosX: 1 });
  const left = bustSwing({ ParamBodyPosX: -1 });
  assert.ok(right.peakX < -0.01, JSON.stringify(right));
  assert.ok(Math.abs(right.peakX + left.peakX) < 1e-9);
});

test('shifting up, or toward the viewer, leaves the bust low', () => {
  assert.ok(bustSwing({ ParamBodyPosY: 1 }).peakY > 0.01);
  assert.ok(bustSwing({ ParamBodyPosZ: 1 }).peakY > 0.01);
});

test('a shift that is not a number is no shift', () => {
  const broken = bustSwing({ ParamBodyPosX: NaN, ParamBodyPosY: Infinity });
  assert.ok(Math.abs(broken.peakX) < 1e-6 && Math.abs(broken.peakY) < 1e-6, JSON.stringify(broken));
});

test('a jump of any size counts as the capped speed, so one bad frame cannot throw the bust', () => {
  const jump = (size) => {
    const engine = new Live2DPhysicsEngine();
    const params = createDefaultParams();
    engine.update(1 / 60, params, config, false);
    params.ParamBodyPosX = size;
    let peak = 0;
    for (let i = 0; i < 60; i++)
      peak = Math.max(peak, Math.abs(engine.update(1 / 60, params, config, false).ParamBustX));
    return peak;
  };
  assert.equal(jump(1), jump(50));
  assert.ok(jump(1) > 0);
});

test('30 Hz stepped bodyAngleX keeps 60 Hz and 144 Hz ParamBustY RMS within 2%', () => {
  const rmsBustY = (fps) => {
    const engine = new Live2DPhysicsEngine();
    const dt = 1 / fps;
    let sumSq = 0;
    let count = 0;
    let heldX = 0;
    let nextHold = 0;
    const params = createDefaultParams();
    const totalFrames = Math.round(8 * fps);
    for (let i = 1; i <= totalFrames; i++) {
      const t = i * dt;
      if (t >= nextHold - 1e-9) {
        heldX = 10 * Math.sin(2 * Math.PI * t);
        nextHold += 1 / 30;
      }
      params.ParamBodyAngleX = heldX;
      const out = engine.update(dt, params, config, false);
      if (t > 2) {
        sumSq += out.ParamBustY * out.ParamBustY;
        count++;
      }
    }
    return Math.sqrt(sumSq / count);
  };
  const r60 = rmsBustY(60);
  const r144 = rmsBustY(144);
  const shiftPct = (Math.abs(r144 - r60) / Math.max(1e-9, r60)) * 100;
  assert.ok(r60 > 0.05 && r144 > 0.05, `unexpected rms: ${r60}, ${r144}`);
  assert.ok(shiftPct < 2, `60 vs 144 Hz ParamBustY RMS shift ${shiftPct.toFixed(3)}% >= 2%`);
});

test('bustSoftness=2.0 scales smoothly without collapsing under sinusoidal body motion', () => {
  const measurePeak = (amp, bustSoftness) => {
    const engine = new Live2DPhysicsEngine();
    const softCfg = { ...config, bustSoftness };
    const params = createDefaultParams();
    let peakX = 0;
    for (let i = 1; i <= 480; i++) {
      const t = i / 60;
      params.ParamBodyAngleX = amp * Math.sin(4 * Math.PI * t);
      const out = engine.update(1 / 60, params, softCfg, false);
      if (t > 2) peakX = Math.max(peakX, Math.abs(out.ParamBustX));
    }
    return peakX;
  };
  // At 2 Hz, scaling fxMax by 1/soft^2 collapsed soft=2.0 to ~0.37–0.38; uncoupled caps stay responsive.
  const peakAmp5 = measurePeak(5, 2);
  const peakAmp10 = measurePeak(10, 2);
  assert.ok(peakAmp5 > 0.55, `expected soft=2.0 amp=5 peak (${peakAmp5}) > 0.55`);
  assert.ok(peakAmp10 > 0.85, `expected soft=2.0 amp=10 peak (${peakAmp10}) > 0.85`);
  assert.ok(
    peakAmp10 > peakAmp5 * 1.4,
    `expected soft=2.0 to keep scaling with amp (${peakAmp5} -> ${peakAmp10})`
  );
});
