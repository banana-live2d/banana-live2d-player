import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { Live2DPhysicsEngine } from '../src/engine/physics.ts';
import { createDefaultParams } from '../src/types/live2d.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';

const rigRaw = () => createSyntheticRigRaw();
const cfg = {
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
const OUT = [
  'ParamHairFront',
  'ParamHairSide2',
  'ParamHairBack2',
  'ParamAhoge',
  'ParamCatEarBounce',
  'ParamSkirtSway',
  'ParamRibbonSway',
  'ParamBustX',
];
const pose = (t) => ({
  ...createDefaultParams(),
  ParamAngleX: 25 * Math.sin(t * 2.3),
  ParamAngleZ: 15 * Math.sin(t * 1.4),
  ParamBodyAngleX: 8 * Math.sin(t * 1.1),
  ParamAngleY: -16 * Math.exp(-(((t - 2) / 0.08) ** 2)),
});

function run(dtOf, rig = rigRaw()) {
  const m = parseRigManifest(rig, 'langcore');
  const e = new Live2DPhysicsEngine();
  e.setChains(m.physics, m.physicsFps);
  const samples = [];
  let t = 0,
    next = 1 / 30;
  while (samples.length < 120) {
    const dt = Math.min(dtOf(), next - t + 1e-12);
    t += dt;
    const o = e.update(dt, pose(t), cfg, false);
    if (t >= next - 1e-9) {
      samples.push(OUT.map((k) => o[k]));
      next += 1 / 30;
    }
  }
  return samples;
}
const maxDiff = (a, b) =>
  Math.max(...a.flatMap((row, i) => row.map((v, k) => Math.abs(v - b[i][k]))));

test('physics no longer depends on the frame rate: 144 fps and a jittery 20-200 fps match 60 fps', () => {
  const ref = run(() => 1 / 60);
  assert.ok(
    maxDiff(
      run(() => 1 / 144),
      ref
    ) < 0.01
  );
  let s = 7;
  const rnd = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
  assert.ok(
    maxDiff(
      run(() => 1 / (20 + rnd() * 180)),
      ref
    ) < 0.01
  );
});

test('a long stall does not fling the chains', () => {
  const e = new Live2DPhysicsEngine();
  const m = parseRigManifest(rigRaw(), 'langcore');
  e.setChains(m.physics, m.physicsFps);
  let t = 0;
  for (let i = 0; i < 300; i++) {
    const dt = i === 120 ? 2.5 : 1 / 60; // a 2.5 s freeze (tab in background), then normal frames
    t += dt;
    const o = e.update(dt, pose(t), cfg, false);
    for (const k of OUT)
      assert.ok(Number.isFinite(o[k]) && Math.abs(o[k]) <= 1.6, `${k} at frame ${i}: ${o[k]}`);
  }
});

test('limit caps the move input and mix scales the outputs', () => {
  // Extra swing caused by a tracking jump (head snaps to 30 deg in one frame and stays), over the idle sway.
  const spike = (rig) => {
    const m = parseRigManifest(rig, 'langcore');
    const glitch = new Live2DPhysicsEngine(),
      calm = new Live2DPhysicsEngine();
    glitch.setChains(m.physics, m.physicsFps);
    calm.setChains(m.physics, m.physicsFps);
    let peak = 0;
    for (let i = 0; i < 90; i++) {
      const a = glitch.update(
        1 / 60,
        { ...createDefaultParams(), ParamAngleX: i >= 30 ? 30 : 0 },
        cfg,
        false
      );
      const b = calm.update(1 / 60, createDefaultParams(), cfg, false);
      peak = Math.max(peak, Math.abs(a.ParamHairSide2 - b.ParamHairSide2));
    }
    return peak;
  };
  const unlimited = () => {
    const raw = rigRaw();
    delete raw.physics.chains.find((c) => c.id === 'hair_side').limit; // 语核酱 ships with a limit
    return raw;
  };
  const free = spike(unlimited());
  const limited = unlimited();
  limited.physics.chains.find((c) => c.id === 'hair_side').limit = 2;
  assert.ok(free > 0.2, `glitch swing ${free}`);
  assert.ok(spike(limited) < free * 0.6, `${spike(limited)} vs ${free}`);
  const half = unlimited();
  half.physics.chains.find((c) => c.id === 'hair_side').mix = 0.5;
  // 语核酱's own limit leaves a 30 deg snap partly through, but caps it.
  assert.ok(spike(rigRaw()) < free, `${spike(rigRaw())} vs ${free}`);
  assert.ok(Math.abs(spike(half) - free * 0.5) < 1e-6, `${spike(half)} vs ${free * 0.5}`);
});

test('physics rate and chain limit / mix are validated', () => {
  const raw = rigRaw();
  raw.physics.fps = 240;
  raw.physics.chains[0].limit = -1;
  raw.physics.chains[1].mix = 2;
  const text = rigErrors(raw);
  assert.match(text, /"physics.fps": expected 30\.\.120 steps per second, got 240/);
  assert.match(text, /hair_front\)\.limit: expected a positive number, got -1/);
  assert.match(text, /hair_side\)\.mix: expected 0\.\.1, got 2/);
});
