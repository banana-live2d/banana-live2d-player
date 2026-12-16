import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { controlMatrix, expandPose } from '../src/engine/controlGrid.ts';
import { mirrorPose } from '../src/engine/keyformMirror.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';

const rigRaw = () => createSyntheticRigRaw();
const byId = (list, id) => list.find((d) => d.id === id);
const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test('moving every control point by the same amount moves every lattice point by it', () => {
  const m = controlMatrix(8, 10, 3, 3);
  const out = expandPose({ dx: Array(16).fill(5), dy: Array(16).fill(-2) }, m, 99);
  for (let i = 0; i < 99; i++) {
    close(out.dx[i], 5);
    close(out.dy[i], -2);
  }
});

test('a linear field on the control net comes out linear on the lattice', () => {
  // control point (i, j) at (i/3, j/3) gets dx = 12 * u, dy = 6 * v
  const dx = [],
    dy = [];
  for (let j = 0; j <= 3; j++)
    for (let i = 0; i <= 3; i++) {
      dx.push(12 * (i / 3));
      dy.push(6 * (j / 3));
    }
  const out = expandPose({ dx, dy }, controlMatrix(8, 10, 3, 3), 99);
  for (let r = 0; r <= 10; r++)
    for (let c = 0; c <= 8; c++) {
      close(out.dx[r * 9 + c], 12 * (c / 8));
      close(out.dy[r * 9 + c], 6 * (r / 10));
    }
});

test('a deformer written as a control net renders through its lattice; a mirror of it mirrors the net', () => {
  const raw = rigRaw();
  const nose = byId(raw.deformers, 'ahoge'); // lattice [2, 2], stored as lattice
  const ctrlForms = nose.keyforms.forms.map((f) =>
    f ? { dx: [1, 2, 3, 4], dy: [0, 0, 1, 1] } : null
  );
  nose.control = [1, 1];
  nose.keyforms.forms = ctrlForms;
  const L = byId(raw.deformers, 'ear_L');
  const { id, parent, parts } = L;
  const earR = byId(raw.deformers, 'ear_R'); // lattice [2, 2]
  earR.control = [2, 1];
  earR.keyforms.forms = earR.keyforms.forms.map((f) =>
    f ? { dx: [1, 2, 3, 4, 5, 7], dy: [0, 0, 1, 1, 2, 3] } : null
  );
  raw.deformers[raw.deformers.indexOf(L)] = { id, parent, parts, mirrorOf: 'ear_R' };
  const m = parseRigManifest(raw, 'langcore');
  const N = byId(m.head9Axis.deformers, 'ahoge');
  assert.deepEqual(N.control, [1, 1]);
  assert.equal(N.keyforms.forms.find(Boolean).dx.length, 9); // sampled onto the 3 x 3 lattice points
  assert.equal(N.controlKeyforms.forms.find(Boolean).dx.length, 4);
  const R = byId(m.head9Axis.deformers, 'ear_R'),
    EL = byId(m.head9Axis.deformers, 'ear_L');
  assert.deepEqual(EL.control, [2, 1]);
  R.keyforms.forms.forEach((f, i) => {
    if (!f) return;
    // ear_L at the mirrored key index equals the lattice mirror of ear_R
    const cols = R.keyforms.keys[0].length;
    const j = cols - 1 - (i % cols) + cols * Math.floor(i / cols);
    const want = mirrorPose(f, 2, 2, false);
    EL.keyforms.forms[j].dx.forEach((v, k) => close(v, want.dx[k], 1e-9));
    EL.keyforms.forms[j].dy.forEach((v, k) => close(v, want.dy[k], 1e-9));
  });
});

test('control grid mistakes are reported', () => {
  const raw = rigRaw();
  byId(raw.deformers, 'nose').control = [3, 3]; // finer than its [2, 2] lattice
  byId(raw.deformers, 'mouth').control = [2, 2]; // but forms still hold 25 lattice points
  byId(raw.deformers, 'head').control = [1, 1]; // rotation deformer
  const text = rigErrors(raw);
  assert.match(text, /nose\).*control": \[3, 3\] is finer than the lattice \[2, 2\]/);
  assert.match(text, /mouth\).*expected a 9-number grid, got 25 numbers/);
  assert.match(text, /head\).*a rotation deformer has no control grid/);
});

test('local detail rides on the smooth surface and mirrors with it', () => {
  const raw = rigRaw();
  const R = byId(raw.deformers, 'brow_R'); // lattice [4, 2] -> 15 points
  R.control = [1, 1];
  R.keyforms.forms = R.keyforms.forms.map((f) =>
    f ? { dx: [1, 2, 3, 4], dy: [0, 0, 1, 1], detail: { idx: [6], dx: [5], dy: [-2] } } : null
  );
  const L = byId(raw.deformers, 'brow_L');
  const { id, parent, parts } = L;
  raw.deformers[raw.deformers.indexOf(L)] = { id, parent, parts, mirrorOf: 'brow_R' };
  const m = parseRigManifest(raw, 'langcore');
  const BR = byId(m.head9Axis.deformers, 'brow_R'),
    BL = byId(m.head9Axis.deformers, 'brow_L');
  const smooth = expandPose({ dx: [1, 2, 3, 4], dy: [0, 0, 1, 1] }, controlMatrix(4, 2, 1, 1), 15);
  const f = BR.keyforms.forms.find(Boolean);
  close(f.dx[6], smooth.dx[6] + 5);
  close(f.dy[6], smooth.dy[6] - 2);
  close(f.dx[5], smooth.dx[5]);
  BR.keyforms.forms.forEach((g, i) => {
    if (!g) return;
    const j = (i % 3 === 0 ? 2 : i % 3 === 2 ? 0 : 1) + 3 * Math.floor(i / 3);
    const want = mirrorPose(g, 4, 2, false);
    BL.keyforms.forms[j].dx.forEach((v, k) => close(v, want.dx[k], 1e-9));
    BL.keyforms.forms[j].dy.forEach((v, k) => close(v, want.dy[k], 1e-9));
  });
  const bad = rigRaw();
  const b = byId(bad.deformers, 'brow_R');
  b.control = [1, 1];
  b.keyforms.forms = b.keyforms.forms.map((f) =>
    f ? { dx: [0, 0, 0, 0], dy: [0, 0, 0, 0], detail: { idx: [15], dx: [1], dy: [1] } } : null
  );
  assert.match(rigErrors(bad), /detail\.idx\[0\]": expected a lattice point index 0\.\.14, got 15/);
});
