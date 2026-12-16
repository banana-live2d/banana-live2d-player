import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { Live2DPhysicsEngine } from '../src/engine/physics.ts';
import { createDefaultParams } from '../src/types/live2d.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';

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
  'ParamHairSide1',
  'ParamHairSide2',
  'ParamHairBack1',
  'ParamHairBack2',
  'ParamAhoge',
  'ParamCatEarBounce',
  'ParamEyeJellyX',
  'ParamEyeJellyY',
  'ParamLashWiggle',
  'ParamSkirtSway',
  'ParamRibbonSway',
];
const rigRaw = () => createSyntheticRigRaw();

// A busy 4 s: head turns, nods, rolls, body sways, blinks, gaze flicks, smiles, gyro shake.
function drive(eng) {
  const rows = [];
  for (let i = 0; i < 240; i++) {
    const t = i / 60;
    const p = {
      ...createDefaultParams(),
      ParamAngleX: 30 * Math.sin(t * 2.1),
      ParamAngleY: 20 * Math.sin(t * 3.3),
      ParamAngleZ: 25 * Math.sin(t * 1.7),
      ParamBodyAngleX: 10 * Math.sin(t * 1.3),
      ParamBodyAngleZ: 8 * Math.sin(t * 2.6),
      ParamBodyPosX: Math.sin(t * 4),
      ParamBodyPosY: 0.6 * Math.sin(t * 5),
      ParamBodyPosZ: 0.4 * Math.sin(t * 2),
      ParamEyeBallX: Math.sin(t * 6),
      ParamEyeBallY: Math.cos(t * 5),
      ParamEyeLOpen: i % 50 < 6 ? 0 : 1,
      ParamEyeROpen: i % 50 < 6 ? 0 : 1,
      ParamEyeLSmile: t > 2 ? 1 : 0,
      ParamEyeRSmile: t > 2 ? 1 : 0,
      ParamEyeStarry: t > 3 ? 1 : 0,
      ParamBreath: 0.5 + 0.5 * Math.sin(t),
    };
    const out = eng.update(1 / 60, p, cfg, false, {
      gravityX: 0.3 * Math.sin(t),
      gravityY: 0.2,
      impulseX: i === 100 ? 1 : 0,
      impulseY: 0,
    });
    rows.push(OUT.map((k) => out[k]));
  }
  return rows;
}

// The 8 s performance of scripts/rig-motion.cjs: turn, turn back, nod, tilt, sway, hop, smile.
function perform(eng) {
  const ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
  const seg = (t, a, b) => ease((t - a) / (b - a));
  const rows = [];
  for (let i = 0; i < 480; i++) {
    const t = i / 60;
    const turn = 25 * (seg(t, 0.5, 0.72) - seg(t, 2.0, 2.22));
    const tilt = 20 * (seg(t, 4.2, 4.45) - seg(t, 5.4, 5.65));
    const sway = t > 5.7 && t < 6.4 ? 7 * Math.sin(((t - 5.7) * Math.PI * 2) / 0.7) : 0;
    const hop = t > 6.4 && t < 6.7 ? Math.sin(((t - 6.4) / 0.3) * Math.PI) : 0;
    const smile = seg(t, 7.2, 7.4);
    const out = eng.update(
      1 / 60,
      {
        ...createDefaultParams(),
        ParamAngleX: turn,
        ParamAngleY: -16 * (seg(t, 3.2, 3.36) - seg(t, 3.36, 3.6)),
        ParamAngleZ: tilt,
        ParamBodyAngleX: turn / 3 + sway,
        ParamBodyAngleZ: tilt / 4,
        ParamBodyPosY: -0.6 * hop,
        ParamEyeLSmile: smile,
        ParamEyeRSmile: smile,
        ParamEyeStarry: smile * 0.8,
      },
      { ...cfg, breathEnabled: true },
      false
    );
    rows.push(OUT.map((k) => out[k]));
  }
  return rows;
}
const pinned = (rows) => OUT.map((_, k) => rows.filter((r) => Math.abs(r[k]) >= 1.24).length);

test('语核酱 physics (cute tuning): nothing pins at the clamp in a normal performance, far less under extreme motion', () => {
  const eng = new Live2DPhysicsEngine();
  eng.setChains(parseRigManifest(rigRaw(), 'langcore').physics);
  const normal = pinned(perform(eng));
  assert.deepEqual(
    normal,
    OUT.map(() => 0),
    `pinned frames per output: ${OUT.map((o, k) => `${o}=${normal[k]}`).join(' ')}`
  );

  // Old tuning (built-in chains + her former pack tuning) vs now, under the busy drive.
  const old = new Live2DPhysicsEngine();
  old.setHairTuning({ damping: 1.6, impulse: 0.75 });
  const now = new Live2DPhysicsEngine();
  now.setChains(parseRigManifest(rigRaw(), 'langcore').physics);
  const before = pinned(drive(old)).reduce((a, b) => a + b, 0);
  const after = pinned(drive(now)).reduce((a, b) => a + b, 0);
  assert.ok(
    after <= before * 0.6,
    `pinned frames under the busy drive: before ${before}, after ${after}`
  ); // 519 -> 286 when tuned
});

test('editing a chain in data changes only that chain', () => {
  const raw = rigRaw();
  const ahoge = raw.physics.chains.find((c) => c.id === 'ahoge');
  ahoge.nodes[0].stiffness *= 0.5; // floppier ahoge
  const base = new Live2DPhysicsEngine();
  base.setChains(parseRigManifest(rigRaw(), 'langcore').physics);
  const edited = new Live2DPhysicsEngine();
  edited.setChains(parseRigManifest(raw, 'langcore').physics);
  const a = drive(base),
    b = drive(edited);
  const col = (rows, id) => rows.map((r) => r[OUT.indexOf(id)]);
  assert.notDeepEqual(col(a, 'ParamAhoge'), col(b, 'ParamAhoge'));
  for (const id of OUT.filter((o) => o !== 'ParamAhoge'))
    assert.deepEqual(col(a, id), col(b, id), id);
});

test('physics problems are all reported in one pass, with paths and actual values', () => {
  const raw = rigRaw();
  const [front, side, , ahoge] = raw.physics.chains;
  front.nodes[0].stiffness = 0; // must be > 0
  side.move.push({ param: 'ParamHeadSpin', weight: 1 }); // unknown parameter
  side.outputs[1].node = 5; // no such segment
  ahoge.outputs.push({ param: 'ParamHairFront', node: 0 }); // already written by hair_front
  raw.physics.chains[4].angle.push({ signal: 'wind', weight: 1 }); // unknown signal
  raw.physics.chains[5].angle.push({ param: 'ParamRibbonSway', weight: 1 }); // reads a later chain's output
  const text = rigErrors(raw);
  for (const needle of [
    /hair_front\)\.nodes\[0\].*stiffness": expected > 0, got 0/,
    /hair_side\)\.move\[\d+\].*Unknown parameter "ParamHeadSpin"/,
    /hair_side\)\.outputs\[1\].*segment index 0\.\.1, got 5/,
    /ahoge\)\.outputs\[1\].*ParamHairFront is already written by chain "hair_front"/,
    /cat_ear\)\.angle\[\d+\].*Unknown signal "wind"/,
    /eye_jelly_x\).*reads ParamRibbonSway, which chain "ribbon" writes; list "ribbon" before "eye_jelly_x"/,
  ])
    assert.match(text, needle);
  assert.equal(text.split('\n').length, 6, text);
});
