import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';
import { compileKeyforms, evalKeyformsInto } from '../src/engine/keyforms.ts';
import { controlMatrix, expandPose } from '../src/engine/controlGrid.ts';
import { mirrorPose } from '../src/engine/keyformMirror.ts';
import { evalBlendScalar } from '../src/engine/blends.ts';

const rigRaw = () => createSyntheticRigRaw();
const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);
// eye_R is a [6, 2] control net on a [6, 6] lattice: blend forms are 7 x 3 control points.
const lift = {
  dx: Array(21).fill(0),
  dy: [0, 0, 0, 0, 0, 0, 0, -1, -1, -2, -2, -2, -1, -1, -2, -3, -4, -4, -4, -3, -2],
};

test('a shape blend is written like the deformer (control points), sampled onto its lattice, base zero', () => {
  const raw = rigRaw();
  raw.blends = [
    {
      id: 'smile_lift_R',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      deformers: { eye_R: { 1: lift } },
    },
  ];
  const m = parseRigManifest(raw, 'langcore');
  const [b] = m.blends;
  assert.equal(b.param, 'ParamEyeRSmile');
  const t = b.deformers[0];
  assert.equal(m.head9Axis.deformers[t.deformer].id, 'eye_R');
  const want = expandPose(lift, controlMatrix(6, 6, 6, 2), 49);
  assert.deepEqual(t.keyforms.forms[0].dy, Array(49).fill(0));
  t.keyforms.forms[1].dy.forEach((v, i) => close(v, want.dy[i]));
  // Half smile adds half the difference.
  const c = compileKeyforms(t.keyforms, 49);
  const dx = new Float32Array(49),
    dy = new Float32Array(49);
  assert.equal(evalKeyformsInto(c, { ParamEyeRSmile: 0 }, dx, dy), false);
  evalKeyformsInto(c, { ParamEyeRSmile: 0.5 }, dx, dy);
  dy.forEach((v, i) => close(v, want.dy[i] / 2, 1e-5));
});

test('a mirrored blend maps parameter, deformers and parts to the other side', () => {
  const raw = rigRaw();
  raw.blends = [
    {
      id: 'smile_R',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      deformers: { eye_R: { 1: lift } },
      parts: { eye_R_lashes_lower: { 1: { opacity: -0.3 } } },
    },
    { id: 'smile_L', mirrorOf: 'smile_R' },
  ];
  const m = parseRigManifest(raw, 'langcore');
  const [r, l] = m.blends;
  assert.equal(l.param, 'ParamEyeLSmile');
  assert.equal(l.mirrorOf, 'smile_R');
  assert.equal(m.head9Axis.deformers[l.deformers[0].deformer].id, 'eye_L');
  assert.deepEqual(l.parts, [{ part: 'eye_L_lashes_lower', opacity: [0, -0.3] }]);
  const want = mirrorPose(r.deformers[0].keyforms.forms[1], 6, 6, false);
  l.deformers[0].keyforms.forms[1].dx.forEach((v, i) => close(v, want.dx[i]));
  l.deformers[0].keyforms.forms[1].dy.forEach((v, i) => close(v, want.dy[i]));
});

test('opacity differences interpolate between keys and hold past the ends', () => {
  assert.equal(evalBlendScalar([0, 0.5, 1], [0, -0.2, -0.6], -1), 0);
  close(evalBlendScalar([0, 0.5, 1], [0, -0.2, -0.6], 0.25), -0.1);
  close(evalBlendScalar([0, 0.5, 1], [0, -0.2, -0.6], 0.75), -0.4);
  assert.equal(evalBlendScalar([0, 0.5, 1], [0, -0.2, -0.6], 2), -0.6);
  assert.equal(evalBlendScalar([0, 1], [0, -0.5], NaN), 0);
});

test('blend mistakes are all reported, with the reason', () => {
  const raw = rigRaw();
  raw.blends = [
    { id: 'a', param: 'ParamEyeRSmile', keys: [0, 1], deformers: { eye_X: { 1: lift } } },
    { id: 'b', param: 'ParamEyeRSmile', keys: [0, 1], deformers: { eye_R: { 0: lift } } },
    {
      id: 'c',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      deformers: { eye_R: { 1: { dx: Array(49).fill(0), dy: Array(49).fill(0) } } },
    },
    {
      id: 'd',
      param: 'ParamEyeRSmiel',
      keys: [0, 1],
      parts: { eye_R_iris: { 1: { opacity: 0.5 } } },
    },
    {
      id: 'e',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      parts: { eye_R_iris: { 1: { opacity: 3 } } },
    },
    { id: 'f', mirrorOf: 'zzz' },
    { id: 'g', mirrorOf: 'e', param: 'ParamEyeLSmile' },
    { id: 'h', param: 'ParamEyeRSmile', keys: [0, 1] },
    { id: 'i', mirrorOf: 'a' },
  ];
  const text = rigErrors(raw);
  for (const needle of [
    /blends\[0\] \(a\)\.deformers\.eye_X: no deformer "eye_X"/,
    /\(b\)\.deformers\.eye_R.*key 0 \(0\) is the base and holds no difference/,
    /\(c\)\.deformers\.eye_R.*expected a 21-number grid, got 49 numbers/,
    /\(d\): unknown parameter "ParamEyeRSmiel"/,
    /\(e\)\.parts\.eye_R_iris.*opacity: expected a difference in -1\.\.1, got 3/,
    /\(f\): "mirrorOf" must name a blend listed before it, got "zzz"/,
    /\(g\): a mirrored blend takes only id and mirrorOf; remove param/,
    /\(h\): changes nothing/,
    /\(i\): mirrors "a", which has errors of its own/,
  ])
    assert.match(text, needle);
});

test('brushes fade smoothly, add up, and mirror across the rig axis', async () => {
  const { brushWeight, addVertexShapeInto, mirrorBrushes, blendSegment } =
    await import('../src/engine/blends.ts');
  assert.equal(brushWeight(0, 0, 10, 10), 1);
  close(brushWeight(5, 0, 10, 10), 0.5625);
  assert.equal(brushWeight(10, 0, 10, 10), 0);
  close(brushWeight(0, 2.5, 10, 5), 0.5625);
  const rest = Float32Array.from([100, 100, 105, 100, 200, 100]);
  const out = new Float32Array(6);
  const b = { at: [100, 100], r: [10, 10], move: [2, -4] };
  addVertexShapeInto({ brushes: [b, b], offsets: { idx: [2], dx: [1], dy: [0.5] } }, rest, out);
  assert.deepEqual([...out], [4, -8, 2 * 0.5625 * 2, -8 * 0.5625, 1, 0.5]);
  assert.deepEqual(mirrorBrushes([b], 432), [{ at: [764, 100], r: [10, 10], move: [-2, -4] }]);
  assert.deepEqual(blendSegment([0, 1], -1), [0, 0, 0]);
  assert.deepEqual(blendSegment([0, 0.5, 1], 0.75), [1, 2, 0.5]);
  assert.deepEqual(blendSegment([0, 1], 3), [1, 1, 0]);
});

test('part brushes parse, mirror onto the twin part, and warn before they fold', () => {
  const raw = rigRaw();
  raw.blends = [
    {
      id: 'flick_R',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      parts: {
        eye_R_lashes_upper: {
          1: { brushes: [{ at: [345, 273], r: [22, 16], move: [-2, -4] }], opacity: -0.1 },
        },
      },
    },
    { id: 'flick_L', mirrorOf: 'flick_R' },
    {
      id: 'big',
      param: 'ParamEyeLSmile',
      keys: [0, 1],
      parts: { eye_L_lashes_upper: { 1: { brushes: [{ at: [500, 270], r: 6, move: [0, -6] }] } } },
    },
  ];
  const manifest = parseRigManifest(raw, 'langcore');
  const [r, l] = manifest.blends;
  assert.deepEqual(r.parts[0].shapes[0], { brushes: [] });
  assert.deepEqual(r.parts[0].shapes[1].brushes, [{ at: [345, 273], r: [22, 16], move: [-2, -4] }]);
  assert.equal(l.parts[0].part, 'eye_L_lashes_upper');
  assert.deepEqual(l.parts[0].opacity, [0, -0.1]);
  const axis = raw.mirrorAxisX ?? raw.canvasWidth / 2;
  assert.deepEqual(l.parts[0].shapes[1].brushes, [
    { at: [2 * axis - 345, 273], r: [22, 16], move: [2, -4] },
  ]);
});

test('raw vertex offsets are tied to the mesh they were written for', () => {
  const raw = rigRaw();
  const part = raw.parts.find((p) => p.id === 'eye_R_lashes_upper');
  const hash = part.mesh.hash;
  const off = { idx: [0, 3], dx: [1, 0], dy: [0, -1] };
  raw.blends = [
    {
      id: 'ok',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      parts: { eye_R_lashes_upper: { mesh: hash, 1: off } },
    },
  ];
  const m = parseRigManifest(raw, 'langcore');
  assert.deepEqual(m.blends[0].parts[0].shapes[1].offsets, off);
  assert.equal(m.blends[0].parts[0].meshHash, hash);
  raw.blends = [
    {
      id: 'stale',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      parts: { eye_R_lashes_upper: { mesh: 'deadbeef', 1: off } },
    },
    { id: 'grid', param: 'ParamEyeRSmile', keys: [0, 1], parts: { face_base: { 1: off } } },
    {
      id: 'far',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      parts: { eye_R_lashes_upper: { 1: { brushes: [{ at: [10, 10], r: 5, move: [1, 1] }] } } },
    },
    {
      id: 'src',
      param: 'ParamEyeRSmile',
      keys: [0, 1],
      parts: { eye_R_lashes_upper: { mesh: hash, 1: off } },
    },
    { id: 'mir', mirrorOf: 'src' },
  ];
  const text = rigErrors(raw);
  assert.match(
    text,
    /\(stale\).*written against mesh "deadbeef", but "eye_R_lashes_upper" has mesh/
  );
  assert.match(text, /\(grid\).*raw offsets need a custom mesh on "face_base"; use brushes/);
  assert.match(text, /\(far\).*does not reach the part/);
  assert.match(
    text,
    /\(mir\).*raw vertex offsets, which belong to its own mesh; write brushes to mirror it/
  );
});
