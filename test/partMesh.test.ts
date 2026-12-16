import assert from 'node:assert/strict';
import { test } from 'vitest';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { gridOnlyReason, meshHash } from '../src/engine/partMesh.ts';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';

test('a part mesh parses with its hash and is part of the rig fingerprint', () => {
  const raw = createSyntheticRigRaw() as {
    parts: Array<{
      id: string;
      bounds: { x: number; y: number; w: number; h: number };
      mesh?: unknown;
    }>;
  };
  const part = raw.parts.find((p) => p.id === 'ahoge')!;
  const { x, y, w, h } = part.bounds;
  const vertices = [x, y, x + w, y, x + w, y + h, x, y + h];
  const triangles = [0, 1, 2, 0, 2, 3];
  const before = parseRigManifest(createSyntheticRigRaw(), 'synthetic' as never).contentHash;
  part.mesh = { vertices, triangles, hash: meshHash(vertices, triangles) };
  const m = parseRigManifest(raw, 'synthetic' as never);
  assert.deepEqual(m.parts.find((p) => p.id === 'ahoge')?.mesh?.triangles, triangles);
  assert.notEqual(m.contentHash, before);
});

test('mesh mistakes say what is wrong', () => {
  const bad = (mesh: unknown) => {
    const raw = createSyntheticRigRaw() as {
      parts: Array<{
        id: string;
        bounds: { x: number; y: number; w: number; h: number };
        mesh?: unknown;
      }>;
    };
    raw.parts.find((p) => p.id === 'ahoge')!.mesh = mesh;
    return () => parseRigManifest(raw, 'synthetic' as never);
  };
  const { x, y, w, h } = (
    createSyntheticRigRaw() as {
      parts: Array<{ id: string; bounds: { x: number; y: number; w: number; h: number } }>;
    }
  ).parts.find((p) => p.id === 'ahoge')!.bounds;
  const v = [x, y, x + w, y, x, y + h];
  assert.throws(
    bad({ vertices: v, triangles: [0, 1, 2], hash: 'nope' }),
    /hash to "[0-9a-f]{8}": regenerate the mesh in the tool that made the rig/
  );
  assert.throws(
    bad({ vertices: v, triangles: [0, 1, 3], hash: meshHash(v, [0, 1, 3]) }),
    /index triples, each below 3/
  );
  const out = [x - 5, y, x + w, y, x, y + h];
  assert.throws(
    bad({ vertices: out, triangles: [0, 1, 2], hash: meshHash(out, [0, 1, 2]) }),
    /point 0 .* is outside the part box/
  );
  assert.throws(bad({ vertices: [x, y], triangles: [0, 0, 0], hash: 'x' }), /at least 3 points/);
});

test('effects that work on grid rows keep the grid', () => {
  const none = {
    faceTurnFace: false,
    mouthLine: false,
    softBust: false,
    collarNeck: false,
    grip: false,
  };
  assert.equal(gridOnlyReason(none), null);
  assert.match(gridOnlyReason({ ...none, faceTurnFace: true })!, /jaw/);
  assert.match(gridOnlyReason({ ...none, grip: true })!, /grip/);
  assert.match(gridOnlyReason({ ...none, partGrid: true })!, /per grid vertex/);
});
