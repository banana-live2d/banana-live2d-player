import assert from 'node:assert/strict';
import { test } from 'vitest';
import { softLimit } from '../src/engine/bezierWarp.ts';

test('softLimit is the identity up to the knee and odd', () => {
  for (const v of [0, 0.1, 0.5, 0.75]) {
    assert.equal(softLimit(v), v);
    assert.equal(softLimit(-v), -v);
  }
});

test('softLimit eases into +-1.25 without a kink and never reaches it', () => {
  let prev = softLimit(0.75);
  for (let v = 0.76; v < 6; v += 0.01) {
    const y = softLimit(v);
    assert.ok(y > prev && y < 1.25, `monotone and below the limit at ${v}`);
    prev = y;
  }
  const slope = (softLimit(0.7501) - softLimit(0.75)) / 0.0001;
  assert.ok(Math.abs(slope - 1) < 1e-3, 'slope 1 at the knee');
  assert.ok(softLimit(1) < 1 && softLimit(1) > 0.9);
});
