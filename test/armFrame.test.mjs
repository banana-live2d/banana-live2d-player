import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { rigErrors } from './helpers/rigErrors.ts';
import { easeOutward, outwardSwingLimit } from '../src/engine/armFrame.ts';

const rigRaw = () => createSyntheticRigRaw();

test('the outward limit is the angle at which the hand reaches the canvas edge', () => {
  // Shoulder at (800, 400), hand 300 px straight below at x = 800; canvas 864 wide.
  const pts = [800, 700];
  const a = outwardSwingLimit(pts, [800, 400], 'L', 864, 0.5);
  assert.ok(Math.abs(800 + 300 * Math.sin(a) - 864) < 1e-6, `${a}`);
  // Mirror: right arm near x = 0.
  const b = outwardSwingLimit([64, 700], [64, 400], 'R', 864, 0.5);
  assert.ok(Math.abs(a - b) < 1e-9);
  // Room to spare: the full angle is allowed.
  assert.equal(outwardSwingLimit([400, 700], [400, 400], 'L', 864, 0.3), 0.3);
  // Already touching the edge at rest: it may not go further out.
  assert.ok(outwardSwingLimit([864, 700], [864, 400], 'L', 864, 0.3) < 1e-9);
});

test('easing keeps small swings, approaches the limit and never passes it', () => {
  assert.ok(Math.abs(easeOutward(0.001, 0.1) - 0.001) < 1e-6);
  assert.ok(easeOutward(10, 0.1) <= 0.1);
  assert.ok(easeOutward(0.2, 0.1) > 0.09);
  assert.equal(easeOutward(-0.2, 0.1), -0.2);
  assert.equal(easeOutward(0.2, Infinity), 0.2);
  assert.equal(easeOutward(0.2, 0), 0);
});

test('armSwing parses with defaults and reports mistakes', () => {
  const raw = rigRaw();
  raw.armSwing = { keepInFrame: true, out: 0.1 };
  assert.deepEqual(parseRigManifest(raw, 'langcore').armSwing, {
    in: 0.25,
    out: 0.1,
    keepInFrame: true,
  });
  delete raw.armSwing;
  assert.equal(parseRigManifest(raw, 'langcore').armSwing, null);
  raw.armSwing = { out: 3, keepInFrame: 'yes', wave: 1 };
  const text = rigErrors(raw);
  assert.match(text, /armSwing: unknown key "wave"/);
  raw.armSwing = { out: 3 };
  assert.match(rigErrors(raw), /"out": expected 0\.\.1\.2 radians/);
});
