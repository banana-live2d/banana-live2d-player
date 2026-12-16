import { test } from 'vitest';
import assert from 'node:assert/strict';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';
import {
  ROLE_INFO,
  ROLE_NAMES,
  Role,
  declaredRole,
  headDeformerMayCarry,
  isRigRole,
  movesWithHead,
  sideSign,
} from '../src/engine/rigRoles.ts';

test('role constants are the rig.json names', () => {
  assert.equal(Role.EYE_PUPIL, 'eye_pupil');
  assert.equal(Role.MOUTH_TONGUE_OUT, 'mouth_tongue_out');
  assert.equal(Object.keys(Role).length, ROLE_NAMES.length);
  for (const name of ROLE_NAMES) assert.equal(Role[name.toUpperCase()], name);
});

test('isRigRole accepts table names only', () => {
  assert.ok(isRigRole('face_base'));
  for (const bad of ['FACE_BASE', 'face', '', 'toString', 'constructor', undefined, null, 3]) {
    assert.equal(isRigRole(bad), false, String(bad));
  }
});

test('face, eyes, mouth, hair and headwear move with the head; torso, limbs and cloth do not', () => {
  for (const name of ROLE_NAMES) {
    const { family } = ROLE_INFO[name];
    if (['face', 'eye', 'mouth', 'hair', 'headwear'].includes(family))
      assert.ok(movesWithHead(name), name);
    if (['torso', 'limb', 'cloth'].includes(family)) assert.equal(movesWithHead(name), false, name);
  }
  assert.ok(movesWithHead('prop_head'));
  assert.equal(movesWithHead('prop_hand'), false);
  assert.equal(movesWithHead('prop_float'), false);
  assert.ok(movesWithHead('fallback_head'));
  assert.equal(movesWithHead('fallback_body'), false);
});

test('a head deformer may carry head parts and the jaw shadow, nothing else', () => {
  assert.equal(movesWithHead('neck_shadow'), false);
  assert.ok(headDeformerMayCarry('neck_shadow'));
  for (const name of ROLE_NAMES) {
    if (name === 'neck_shadow') continue;
    assert.equal(headDeformerMayCarry(name), movesWithHead(name), name);
  }
});

test("side: the character's left is +1, her right -1", () => {
  assert.equal(sideSign('L'), 1);
  assert.equal(sideSign('R'), -1);
  assert.equal(sideSign('C'), 0);
  assert.equal(sideSign(undefined), 0);
});

test('declaredRole reads role and side, and nothing from the id', () => {
  assert.deepEqual(declaredRole({ role: 'eye_iris', side: 'R' }), {
    role: 'eye_iris',
    side: -1,
    borrowed: false,
  });
  assert.deepEqual(declaredRole({ role: 'nose' }), { role: 'nose', side: 0, borrowed: false });
  assert.equal(declaredRole({}), null);
  assert.equal(declaredRole({ id: 'eye_L_iris' }), null);
  assert.equal(declaredRole({ role: 'eyeball' }), null);
});

test('roleAs borrows the motion of another role and drops the side', () => {
  assert.deepEqual(declaredRole({ role: 'face_extra', side: 'L', roleAs: 'face_base' }), {
    role: 'face_base',
    side: 0,
    borrowed: true,
  });
  assert.equal(declaredRole({ role: 'face_extra', roleAs: 'nothing' }), null);
});

test('every role declared by the bundled format 4 rig is in the table', () => {
  const rig = createSyntheticRigRaw();
  const declared = rig.parts.filter((p) => p.role !== undefined);
  assert.ok(declared.length > 0);
  for (const part of declared) assert.ok(isRigRole(part.role), `${part.id}: ${part.role}`);
});
