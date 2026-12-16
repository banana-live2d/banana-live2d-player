import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { mirrorParam, mirrorPose } from '../src/engine/keyformMirror.ts';
import {
  compileKeyforms,
  evalKeyformsInto,
  evalKeyformsRotationInto,
} from '../src/engine/keyforms.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';

const rigRaw = () => createSyntheticRigRaw();
const byId = (list, id) => list.find((d) => d.id === id);
const ANGLES = [-30, -22.5, -10, -3, 0, 3, 10, 22.5, 30];

test('left/right parameters pair up; centre parameters map to themselves', () => {
  assert.equal(mirrorParam('ParamEyeLOpen'), 'ParamEyeROpen');
  assert.equal(mirrorParam('ParamEyeRSmile'), 'ParamEyeLSmile');
  assert.equal(mirrorParam('ParamBrowLAngle'), 'ParamBrowRAngle');
  assert.equal(mirrorParam('ParamArmR'), 'ParamArmL');
  assert.equal(mirrorParam('ParamAngleX'), 'ParamAngleX');
  assert.equal(mirrorParam('ParamEyeBallX'), 'ParamEyeBallX');
});

test('mirroring a lattice form flips columns and x; twice gives it back', () => {
  const pose = { dx: [1, 2, 3, 4, 5, 6], dy: [7, 8, 9, 10, 11, 12] }; // lattice [2, 1]: 3 x 2 points
  const m = mirrorPose(pose, 2, 1, false);
  assert.deepEqual(m, { dx: [-3, -2, -1, -6, -5, -4], dy: [9, 8, 7, 12, 11, 10] });
  assert.deepEqual(mirrorPose(m, 2, 1, false), pose);
  assert.deepEqual(mirrorPose({ dx: [4], dy: [2], angle: 6, scale: 1.1 }, 1, 1, true), {
    dx: [-4],
    dy: [2],
    angle: -6,
    scale: 1.1,
  });
});

test('eye_L written as mirrorOf eye_R moves as the mirror image of eye_R at every head angle', () => {
  const raw = rigRaw();
  const i = raw.deformers.findIndex((d) => d.id === 'eye_L');
  const { id, name, parent, parts } = raw.deformers[i];
  raw.deformers[i] = { id, name, parent, parts, mirrorOf: 'eye_R' };
  const m = parseRigManifest(raw, 'langcore');
  const R = byId(m.head9Axis.deformers, 'eye_R'),
    L = byId(m.head9Axis.deformers, 'eye_L');
  assert.equal(L.mirrorOf, 'eye_R');
  assert.deepEqual(L.lattice, R.lattice);
  const [cols, rows] = R.lattice,
    n = (cols + 1) * (rows + 1);
  // Box mirrored across the canvas centre (432).
  assert.equal(L.bounds.x, 864 - R.bounds.x - R.bounds.w);
  const cR = compileKeyforms(R.keyforms, n),
    cL = compileKeyforms(L.keyforms, n);
  const rx = new Float32Array(n),
    ry = new Float32Array(n),
    lx = new Float32Array(n),
    ly = new Float32Array(n);
  for (const x of ANGLES)
    for (const y of ANGLES) {
      evalKeyformsInto(cR, { ParamAngleX: -x, ParamAngleY: y }, rx, ry);
      evalKeyformsInto(cL, { ParamAngleX: x, ParamAngleY: y }, lx, ly);
      for (let r = 0; r <= rows; r++)
        for (let c = 0; c <= cols; c++) {
          const a = r * (cols + 1) + c,
            b = r * (cols + 1) + (cols - c);
          assert.ok(
            Math.abs(lx[a] + rx[b]) < 1e-4 && Math.abs(ly[a] - ry[b]) < 1e-4,
            `X${x} Y${y} point ${c},${r}`
          );
        }
    }
});

test('overrides replace single forms of the mirrored grid', () => {
  const raw = rigRaw();
  const i = raw.deformers.findIndex((d) => d.id === 'brow_L');
  const { id, parent, parts } = raw.deformers[i];
  const n = 5 * 3; // lattice [4, 2]
  raw.deformers[i] = {
    id,
    parent,
    parts,
    mirrorOf: 'brow_R',
    overrides: { 5: { dx: Array(n).fill(3), dy: Array(n).fill(-1) } },
  };
  const L = byId(parseRigManifest(raw, 'langcore').head9Axis.deformers, 'brow_L');
  assert.deepEqual(L.keyforms.forms[5].dx, Array(n).fill(3));
  assert.notDeepEqual(L.keyforms.forms[3].dx, Array(n).fill(3));
});

test('a rotation deformer mirrors its angle and origin', () => {
  const raw = rigRaw();
  const head = byId(raw.deformers, 'head');
  head.keyforms.forms[5] = { dx: [4], dy: [0], angle: 6 }; // turned right: rolls +6 deg
  raw.deformers.splice(1, 0, { id: 'head_mirror', parts: [], mirrorOf: 'head' });
  const m = parseRigManifest(raw, 'langcore');
  const H = byId(m.head9Axis.deformers, 'head'),
    M = byId(m.head9Axis.deformers, 'head_mirror');
  assert.deepEqual(M.origin, [864 - H.origin[0], H.origin[1]]);
  const a = new Float32Array(2),
    b = new Float32Array(2);
  for (const x of ANGLES) {
    evalKeyformsRotationInto(compileKeyforms(H.keyforms, 1), { ParamAngleX: x, ParamAngleY: 0 }, a);
    evalKeyformsRotationInto(
      compileKeyforms(M.keyforms, 1),
      { ParamAngleX: -x, ParamAngleY: 0 },
      b
    );
    assert.ok(Math.abs(a[0] + b[0]) < 1e-5 && Math.abs(a[1] - b[1]) < 1e-5, `X${x}`);
  }
});

test('a symmetric deformer with only the right turn written fills the left turn by mirroring; written forms stay', () => {
  const raw = rigRaw();
  const nose = byId(raw.deformers, 'ahoge'); // lattice [2, 2] stored as lattice; forms: x fastest, keys -30 / 0 / 30
  const written = nose.keyforms.forms[3]; // AngleX -30, AngleY 0: kept because it is written
  for (const i of [0, 6]) nose.keyforms.forms[i] = null; // left-down, left-up: to be mirrored
  nose.keyforms.mirror = true;
  const N = byId(parseRigManifest(raw, 'langcore').head9Axis.deformers, 'ahoge');
  assert.deepEqual(N.keyforms.forms[0], mirrorPose(nose.keyforms.forms[2], 2, 2, false));
  assert.deepEqual(N.keyforms.forms[6], mirrorPose(nose.keyforms.forms[8], 2, 2, false));
  assert.deepEqual(N.keyforms.forms[3], written);
});

test('mirroring mistakes are reported with the reason', () => {
  const raw = rigRaw();
  const eyeL = byId(raw.deformers, 'eye_L');
  eyeL.mirrorOf = 'eye_R'; // still has its own keyforms and lattice
  const pupilL = byId(raw.deformers, 'pupil_L');
  delete pupilL.keyforms;
  delete pupilL.lattice;
  delete pupilL.bounds;
  delete pupilL.control;
  pupilL.mirrorOf = 'pupil_X';
  const browL = byId(raw.deformers, 'brow_L');
  const { id, parent, parts } = browL;
  raw.deformers[raw.deformers.indexOf(browL)] = {
    id,
    parent,
    parts,
    mirrorOf: 'brow_R',
    overrides: { 99: null },
  };
  const ear = byId(raw.deformers, 'ear_R');
  ear.keyforms.axes = ['ParamEyeROpen', 'ParamAngleY'];
  ear.keyforms.keys = [
    [0, 0.5, 1],
    [-30, 0, 30],
  ];
  ear.keyforms.mirror = true;
  const text = rigErrors(raw);
  assert.match(
    text,
    /eye_L\).*Unknown keys "lattice", "keyforms", "control".*its shape comes from mirrorOf/
  );
  assert.match(text, /pupil_L\).*mirrorOf": must name a deformer listed before it, got "pupil_X"/);
  assert.match(text, /brow_L\)\.overrides\.99: form index must be 0\.\.8/);
  assert.match(
    text,
    /ear_R\).*axis "ParamEyeROpen" mirrors to "ParamEyeLOpen", so this deformer cannot mirror itself/
  );
});
