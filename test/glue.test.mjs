import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';
import { applyGlues, gluePairs, glueStrengthAt } from '../src/engine/glue.ts';

const rigRaw = () => createSyntheticRigRaw();
const close = (a, b, eps = 1e-4) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test('pairs come from rest positions within the distance, both ways, inside the box', () => {
  const A = [0, 0, 10, 0, 20, 0];
  const B = [0, 2, 10, 1, 30, 0];
  assert.deepEqual(gluePairs(A, B, 2.5), [0, 0, 1, 1]);
  // Box keeps only the left end.
  assert.deepEqual(gluePairs(A, B, 2.5, { x: -1, y: -1, w: 5, h: 5 }), [0, 0]);
  // B's vertex 1 is the nearest for A's 1 and also within reach of nothing else.
  assert.deepEqual(gluePairs(A, B, 0.5), []);
});

test('strength 1 closes a seam with shared vertices; 0.5 closes half; order does not matter', () => {
  const rest = Float32Array.from([0, 0, 10, 0]);
  const restB = Float32Array.from([0, 0, 10, 0]);
  const run = (strength, flip) => {
    const a = Float32Array.from([0, 4, 10, 4]); // A moved down 4
    const b = Float32Array.from([0, 0, 10, 0]); // B stayed
    // One B vertex paired with both A vertices, plus the straight pairs.
    const g1 = {
      a: { rest, live: a },
      b: { rest: restB, live: b },
      pairs: [0, 0, 1, 1],
      weight: 0.5,
      strength,
    };
    const g2 = {
      a: { rest, live: a },
      b: { rest: restB, live: b },
      pairs: [1, 0],
      weight: 0.5,
      strength,
    };
    applyGlues(flip ? [g2, g1] : [g1, g2], 50);
    return [a, b];
  };
  const [a, b] = run(1, false);
  for (const [ia, ib] of [
    [0, 0],
    [1, 1],
  ]) {
    close(a[2 * ia] - b[2 * ib] - (rest[2 * ia] - restB[2 * ib]), 0, 1e-3);
    close(a[2 * ia + 1] - b[2 * ib + 1], 0, 1e-3);
  }
  const [a2, b2] = run(1, true);
  assert.deepEqual([...a2], [...a]);
  assert.deepEqual([...b2], [...b]);
  const [ah, bh] = run(0.5, false);
  // Half way from the deformed position to the closed one.
  close(ah[1], 4 + 0.5 * (a[1] - 4));
  close(bh[3], 0 + 0.5 * (b[3] - 0));
});

test('weight decides who follows: 1 keeps A where it is and pulls B along', () => {
  const rest = Float32Array.from([0, 0]);
  const a = Float32Array.from([3, 5]),
    b = Float32Array.from([0, 0]);
  applyGlues([
    { a: { rest, live: a }, b: { rest, live: b }, pairs: [0, 0], weight: 1, strength: 1 },
  ]);
  assert.deepEqual([...a], [3, 5]);
  assert.deepEqual([...b], [3, 5]);
});

test('strength over a parameter interpolates and holds past the ends', () => {
  const s = { param: 'ParamAngleX', keys: [-30, 0, 30], values: [0.4, 1, 0.6] };
  close(glueStrengthAt(s, { ParamAngleX: -15 }), 0.7);
  close(glueStrengthAt(s, { ParamAngleX: 99 }), 0.6);
  close(glueStrengthAt(s, {}), 0.4);
  assert.equal(glueStrengthAt(0.3, {}), 0.3);
});

test('glue parses, mirrors box, parts and a sign-flipping parameter', () => {
  const raw = rigRaw();
  raw.glue = [
    {
      id: 'ear_R_face',
      a: 'ear_R',
      b: 'face_base',
      near: 3,
      within: [330, 280, 40, 50],
      weight: 0.2,
      strength: { param: 'ParamAngleX', keys: [-30, 0, 30], values: [0.5, 1, 0.8] },
    },
    { id: 'ear_L_face', mirrorOf: 'ear_R_face' },
  ];
  const m = parseRigManifest(raw, 'langcore');
  const [r, l] = m.glue;
  assert.equal(r.weight, 0.2);
  assert.equal(l.a, 'ear_L');
  assert.equal(l.b, 'face_base');
  const axis = raw.mirrorAxisX ?? raw.canvasWidth / 2;
  assert.deepEqual(l.within, { x: 2 * axis - 330 - 40, y: 280, w: 40, h: 50 });
  // Turning right on one side is turning left on the other.
  assert.deepEqual(l.strength, { param: 'ParamAngleX', keys: [-30, 0, 30], values: [0.8, 1, 0.5] });
  assert.notEqual(m.contentHash, parseRigManifest(rigRaw(), 'langcore').contentHash);
});

test('glue mistakes are all reported, with the reason', () => {
  const raw = rigRaw();
  raw.glue = [
    { id: 'a', a: 'ear_X', b: 'face_base', near: 3 },
    { id: 'b', a: 'ear_R', b: 'ear_R', near: 3 },
    { id: 'c', a: 'ear_R', b: 'face_base', near: 80 },
    { id: 'd', a: 'ear_R', b: 'face_base', near: 3, weight: 2 },
    {
      id: 'e',
      a: 'ear_R',
      b: 'face_base',
      near: 3,
      strength: { param: 'ParamNope', keys: [0, 1], values: [0, 1] },
    },
    {
      id: 'f',
      a: 'ear_R',
      b: 'face_base',
      near: 3,
      strength: { param: 'ParamAngleX', keys: [0, 1], values: [0, 2] },
    },
    { id: 'g', mirrorOf: 'zz' },
    { id: 'h', a: 'ear_R', b: 'face_base', near: 3, glue: true },
  ];
  const text = rigErrors(raw);
  for (const needle of [
    /\(a\): "a": no part "ear_X"/,
    /\(b\): "a" and "b" must be two different parts/,
    /\(c\): "near": expected a pairing distance in 0\.\.50 px, got 80/,
    /\(d\): "weight": expected 0\.\.1/,
    /\(e\): "strength\.param": unknown parameter "ParamNope"/,
    /\(f\): "strength\.values\[1\]": expected 0\.\.1, got 2/,
    /\(g\): "mirrorOf" must name a glue listed before it/,
    /\(h\): unknown key "glue"/,
  ])
    assert.match(text, needle);
});
