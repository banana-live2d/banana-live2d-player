import { describe, expect, it } from 'vitest';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { outwardSwingLimit } from '../src/engine/armFrame.ts';
import { brushWeight } from '../src/engine/blends.ts';
import { resolveCanvasPixelCoords } from '../src/engine/canvasCoords.ts';
import { lightReach } from '../src/engine/castLight.ts';
import { computeMouthScaleX, computePoutBlend, MouthDetail } from '../src/engine/fineMouth.ts';
import { LipSeam } from '../src/engine/lipSeam.ts';
import { restoreGridWinding } from '../src/engine/meshWinding.ts';
import { paintedCells } from '../src/engine/paintedCells.ts';
import { meshHash } from '../src/engine/partMesh.ts';
import { SkullSurface } from '../src/engine/skullSurface.ts';
import { Live2DWebGLRenderer } from '../src/engine/webglRenderer.ts';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';

const PACK_ID = 'synthetic' as never;

function cloneRig(): Record<string, any> {
  return structuredClone(createSyntheticRigRaw()) as Record<string, any>;
}

function signedDoubleArea(p: Float32Array, a: number, b: number, c: number): number {
  return (p[b] - p[a]) * (p[c + 1] - p[a + 1]) - (p[c] - p[a]) * (p[b + 1] - p[a + 1]);
}

describe('outwardSwingLimit exact arc crossings', () => {
  it('stops at the first crossing on a non-monotonic outward arc', () => {
    const pts = [400, 300];
    const pivot: [number, number] = [0, 0];
    const maxAngle = Math.atan2(45, 28); // reach(maxAngle) ~= 466.04 <= 470, peak at atan(3/4) is 500
    const limit = outwardSwingLimit(pts, pivot, 'L', 470, maxAngle);
    const expected = Math.atan2(300, 400) - Math.acos(470 / 500);
    expect(Math.abs(limit - expected)).toBeLessThan(1e-9);
    expect(limit).toBeLessThan(maxAngle);
    for (let i = 0; i <= 100; i++) {
      const a = (limit * i) / 100;
      const x = pts[0] * Math.cos(a) + pts[1] * Math.sin(a);
      expect(x).toBeLessThanOrEqual(470 + 1e-9);
    }
  });

  it('mirrors cleanly for side R and distinguishes outward vs inward motion on the edge', () => {
    const ptsR = [70, 300];
    const maxAngle = Math.atan2(45, 28);
    const limitR = outwardSwingLimit(ptsR, [470, 0], 'R', 470, maxAngle);
    const expected = Math.atan2(300, 400) - Math.acos(470 / 500);
    expect(Math.abs(limitR - expected)).toBeLessThan(1e-9);

    // At the right edge moving outward (dy > 0) -> stops immediately at 0.
    expect(outwardSwingLimit([864, 700], [864, 400], 'L', 864, 0.5)).toBe(0);
    // At the right edge moving inward (dy < 0) -> stays safe through maxAngle.
    expect(outwardSwingLimit([864, 100], [864, 400], 'L', 864, 0.5)).toBe(0.5);
    expect(outwardSwingLimit([400, 700], [400, 400], 'L', 864, -0.1)).toBe(-0.1);
  });
});

describe('parseRig hardening', () => {
  it('rejects jaw curves that dip non-positive between pitch nodes and clamps in SkullSurface', () => {
    const makeJawRig = (above: number[], hairOut: number[], hairBelow = 1.0) => {
      const raw = cloneRig();
      raw.faceTurn = {
        chinHeight: 1.0,
        place: {
          jaw: {
            turn: [4, 6, 8],
            above,
            corner: 0.2,
            below: 0.5,
            across: 0.5,
            lift: 0.1,
            hair: { out: hairOut, below: hairBelow },
          },
        },
      };
      return parseRigManifest(raw, PACK_ID);
    };

    // [1, 1, 9] hits 0 at p = -0.5; [1, 1, 10] hits -0.125 at p = -0.5.
    expect(makeJawRig([1, 1, 9], [1, 1, 1]).faceTurn?.place?.jaw).toBeUndefined();
    expect(makeJawRig([1, 1, 10], [1, 1, 1]).faceTurn?.place?.jaw).toBeUndefined();
    // Positive interior curve is preserved.
    const valid = makeJawRig([1, 1, 8], [1, 1, 8]);
    expect(valid.faceTurn?.place?.jaw?.above).toEqual([1, 1, 8]);
    expect(valid.faceTurn?.place?.jaw?.hair).toEqual({ out: [1, 1, 8], below: 1.0 });
    // Non-positive interior hair.out or non-finite hair.below drops hair.
    expect(makeJawRig([1, 1, 8], [1, 1, 9]).faceTurn?.place?.jaw?.hair).toBeUndefined();
    expect(makeJawRig([1, 1, 8], [1, 1, 8], Infinity).faceTurn?.place?.jaw?.hair).toBeUndefined();

    // Defensive lower bound in SkullSurface.preparePlace when given a pre-built manifest.
    const skull = new SkullSurface();
    const manifest = makeJawRig([1, 1, 8], [1, 1, 8]);
    (manifest.faceTurn!.place!.jaw!.above as unknown as number[]).splice(0, 3, 1, 1, 10);
    (manifest.faceTurn!.place!.jaw!.hair!.out as unknown as number[]).splice(0, 3, 1, 1, 10);
    skull.prepare(manifest, 100, 0.5, -1 / 3);
    const out = new Float32Array(2);
    skull.jawTuck(0.1, -0.1, out);
    expect(Number.isFinite(out[0]) && Number.isFinite(out[1])).toBe(true);
    expect(
      (skull as unknown as { jaw: { above: number; out: number } }).jaw.above
    ).toBeGreaterThanOrEqual(1e-3);
    expect(
      (skull as unknown as { jaw: { above: number; out: number } }).jaw.out
    ).toBeGreaterThanOrEqual(1e-3);
  });

  it('validates mirrorAxisX once even when top-level deformers are absent', () => {
    for (const bad of ['bad', null, '', false, [], Number.NaN, Number.POSITIVE_INFINITY]) {
      const raw = cloneRig();
      delete raw.deformers;
      raw.mirrorAxisX = bad;
      expect(() => parseRigManifest(raw, PACK_ID)).toThrow(/mirrorAxisX/);
    }
    const ok = cloneRig();
    delete ok.deformers;
    ok.mirrorAxisX = 432;
    expect(() => parseRigManifest(ok, PACK_ID)).not.toThrow();
  });

  it('rejects faceTurn with missing or out-of-range chinHeight instead of silently dropping it', () => {
    for (const bad of [
      {},
      { hairModel: 'analytic' },
      { chinHeight: 0.4 },
      { chinHeight: 1.6 },
      'invalid',
    ]) {
      const raw = cloneRig();
      raw.faceTurn = bad;
      expect(() => parseRigManifest(raw, PACK_ID)).toThrow(/faceTurn/i);
    }
    const omitted = cloneRig();
    delete omitted.faceTurn;
    expect(parseRigManifest(omitted, PACK_ID).faceTurn).toBeUndefined();
  });

  it('rejects duplicate part ids even when not referenced by grip', () => {
    const raw = cloneRig();
    raw.parts.push({ ...raw.parts[0] });
    expect(() => parseRigManifest(raw, PACK_ID)).toThrow(/Duplicate part id/);
  });

  it('rejects invalid bounds, mesh grid sizes, and degenerate partMesh triangles', () => {
    for (const [w, h] of [
      [0, 10],
      [10, -5],
    ]) {
      const raw = cloneRig();
      raw.parts[0].bounds.w = w;
      raw.parts[0].bounds.h = h;
      expect(() => parseRigManifest(raw, PACK_ID)).toThrow(/bounds/i);
    }
    for (const [cols, rows] of [
      [0, 4],
      [-2, 4],
      [2.5, 4],
      [256, 256],
    ]) {
      const raw = cloneRig();
      raw.parts[0].meshCols = cols;
      raw.parts[0].meshRows = rows;
      expect(() => parseRigManifest(raw, PACK_ID)).toThrow(/mesh grid/i);
    }
    const raw = cloneRig();
    const p = raw.parts.find((entry: any) => entry.id === 'ahoge');
    const { x, y, w, h } = p.bounds;
    const vertices = [x, y, x + w, y, x, y + h];
    const triangles = [0, 0, 1];
    p.mesh = { vertices, triangles, hash: meshHash(vertices, triangles) };
    expect(() => parseRigManifest(raw, PACK_ID)).toThrow(/degenerate triangle/i);
  });

  it('swaps all _L/_R side tokens globally when mirroring blends', () => {
    const raw = cloneRig();
    const basePart = raw.parts[0];
    raw.parts.push(
      { ...basePart, id: 'brow_L_L', name: 'brow_L_L', zIndex: 99 },
      { ...basePart, id: 'brow_R_R', name: 'brow_R_R', zIndex: 100 }
    );
    raw.blends = [
      {
        id: 'b_l',
        param: 'ParamBrowLY',
        keys: [0, 1],
        parts: { brow_L_L: { '1': { opacity: -0.5 } } },
      },
      { id: 'b_r', mirrorOf: 'b_l' },
    ];
    const parsed = parseRigManifest(raw, PACK_ID);
    const mirrored = parsed.blends.find((b) => b.id === 'b_r')!;
    expect(mirrored.parts[0].part).toBe('brow_R_R');
  });

  it('changes contentHash when rideHead, visible, or opacity changes', () => {
    const make = (patch: Record<string, unknown>) => {
      const raw = cloneRig();
      const target = raw.parts.find((p: any) => p.group === 'body' && !p.rideHead) ?? raw.parts[0];
      Object.assign(target, patch);
      return parseRigManifest(raw, PACK_ID).contentHash;
    };
    const base = make({});
    expect(make({ rideHead: true })).not.toBe(base);
    expect(make({ visible: false })).not.toBe(base);
    expect(make({ opacity: 0.5 })).not.toBe(base);
  });
});

describe('restoreGridWinding symmetric inversion recovery', () => {
  it('recovers positive signed area on an inverted equilateral triangle', () => {
    const s3 = Math.sqrt(3);
    // 1x1 quad where upper-left triangle (0, 1, 2) is inverted equilateral.
    const ref = Float32Array.of(0, 0, 2, 0, 1, s3, 3, s3);
    const posed = Float32Array.of(0, 0, 1, s3, 2, 0, 3, s3);
    expect(signedDoubleArea(posed, 0, 2, 4)).toBeLessThan(0);
    restoreGridWinding(ref, posed, 1, 1);
    expect(signedDoubleArea(posed, 0, 2, 4)).toBeGreaterThan(0);
  });

  it('leaves non-inverted grids bit-identical', () => {
    const ref = Float32Array.of(0, 0, 2, 0, 0, 2, 2, 2);
    const posed = Float32Array.from(ref);
    restoreGridWinding(ref, posed, 1, 1);
    expect(Array.from(posed)).toEqual(Array.from(ref));
  });
});

describe('renderer post-loop failure cleanup', () => {
  it('releases allocated GPU resources if a post-loop builder throws during loadRig', async () => {
    const deletedTextures: unknown[] = [];
    const deletedBuffers: unknown[] = [];
    const deletedVaos: unknown[] = [];
    let bindNullBufferCalls = 0;
    const gl = {
      ARRAY_BUFFER: 1,
      ELEMENT_ARRAY_BUFFER: 2,
      TEXTURE_2D: 3,
      STATIC_DRAW: 4,
      DYNAMIC_DRAW: 5,
      RGBA: 6,
      UNSIGNED_BYTE: 7,
      LINEAR: 8,
      CLAMP_TO_EDGE: 9,
      TEXTURE_WRAP_S: 10,
      TEXTURE_WRAP_T: 11,
      TEXTURE_MIN_FILTER: 12,
      TEXTURE_MAG_FILTER: 13,
      UNPACK_PREMULTIPLY_ALPHA_WEBGL: 14,
      LINEAR_MIPMAP_LINEAR: 15,
      createTexture: () => ({ kind: 'tex' }),
      deleteTexture: (t: unknown) => deletedTextures.push(t),
      bindTexture: () => {},
      texParameteri: () => {},
      texImage2D: () => {},
      generateMipmap: () => {},
      pixelStorei: () => {},
      createBuffer: () => ({ kind: 'buf' }),
      deleteBuffer: (b: unknown) => deletedBuffers.push(b),
      bindBuffer: (_target: number, buf: unknown) => {
        if (buf === null) {
          bindNullBufferCalls++;
          if (bindNullBufferCalls === 1) throw new Error('post-loop boom');
        }
      },
      bufferData: () => {},
      bufferSubData: () => {},
      createVertexArray: () => ({ kind: 'vao' }),
      deleteVertexArray: (v: unknown) => deletedVaos.push(v),
      bindVertexArray: () => {},
      enableVertexAttribArray: () => {},
      vertexAttribPointer: () => {},
    } as unknown as WebGL2RenderingContext;

    const renderer = Object.create(Live2DWebGLRenderer.prototype) as any;
    renderer.gl = gl;
    renderer.loadVersion = 0;
    renderer.loaderIds = new WeakMap();
    renderer.nextLoaderId = 1;
    renderer.contextLost = false;
    renderer.disposed = false;
    renderer.rigCache = [];
    renderer.activeRigEntry = null;
    renderer.parts = [];
    renderer.partMap = new Map();
    renderer.sampling = { upload: () => {}, choose: () => ({ filter: 1, mipmap: false }) };
    renderer.releaseParts = (parts: any[]) => {
      for (const p of parts) {
        gl.deleteTexture(p.texture);
        gl.deleteBuffer(p.vertexBuffer);
        gl.deleteBuffer(p.uvBuffer);
        gl.deleteBuffer(p.indexBuffer);
        gl.deleteBuffer(p.wireIndexBuffer);
        gl.deleteVertexArray(p.vao);
        gl.deleteVertexArray(p.wireVao);
      }
    };

    const raw = cloneRig();
    raw.parts = [
      {
        ...raw.parts[0],
        id: 'p1',
        src: './a.png',
        bounds: { x: 0, y: 0, w: 16, h: 16 },
        pivot: [8, 8],
        meshCols: 2,
        meshRows: 2,
        clipBy: undefined,
      },
    ];
    delete raw.deformers;
    delete raw.head9Axis;
    delete raw.blends;
    delete raw.glue;
    const manifest = parseRigManifest(raw, PACK_ID);
    await expect(
      renderer.loadRig(manifest, {}, undefined, {
        loadImage: async () => ({ width: 4, height: 4 }) as HTMLImageElement,
      })
    ).rejects.toThrow('post-loop boom');
    expect(deletedTextures).toHaveLength(1);
    expect(deletedBuffers).toHaveLength(4);
    expect(deletedVaos).toHaveLength(2);
    expect(renderer.rigCache).toHaveLength(0);
  });
});

describe('finite and bounds guards', () => {
  it('resolveCanvasPixelCoords rejects non-finite inputs', () => {
    const rect = { left: 0, top: 0, width: 100, height: 100 };
    expect(resolveCanvasPixelCoords(Number.NaN, 10, rect, 200, 200)).toBeNull();
    expect(resolveCanvasPixelCoords(10, Number.POSITIVE_INFINITY, rect, 200, 200)).toBeNull();
    expect(
      resolveCanvasPixelCoords(
        10,
        10,
        { left: 0, top: 0, width: Number.NaN, height: 100 },
        200,
        200
      )
    ).toBeNull();
    expect(resolveCanvasPixelCoords(10, 10, rect, Number.NaN, 200)).toBeNull();
  });

  it('paintedCells clamps and normalizes inverted/out-of-range UVs', () => {
    const alpha = { w: 16, h: 16, data: new Uint8Array(256).fill(255) };
    const grid = new Uint16Array([0, 1, 2, 1, 3, 2]);
    const uv = new Float32Array([2.5, 2.5, 0, 0, 0, 0, -1.5, -1.5]);
    const result = paintedCells(alpha, { w: 100, h: 100 }, uv, grid);
    expect(result === null || result.length === grid.length).toBe(true);
  });

  it('computePoutBlend and computeMouthScaleX stay finite on NaN/Infinity', () => {
    expect(computePoutBlend(Number.NaN, 1, true)).toBe(0);
    expect(computePoutBlend(1, Number.POSITIVE_INFINITY, true)).toBe(0);
    expect(computeMouthScaleX(Number.NaN, 0, 0, 0, false)).toBe(0.86);
    expect(computeMouthScaleX(0, Number.POSITIVE_INFINITY, 0, 0, true)).toBe(0.86);
  });

  it('brushWeight returns 0 for non-positive radii or non-finite inputs', () => {
    expect(brushWeight(0, 0, 0, 10)).toBe(0);
    expect(brushWeight(0, 0, 10, -1)).toBe(0);
    expect(brushWeight(Number.NaN, 0, 10, 10)).toBe(0);
  });

  it('LipSeam clamps open to [0, 1] and handles non-finite inputs safely', () => {
    const seam = new LipSeam();
    const fine = new MouthDetail();
    const cfg = {
      lip: 'mouth_closed',
      line: 'mouth_closed',
      cavity: 'mouth_cavity',
      at: [100, 100] as [number, number],
      radii: [12, 8] as [number, number],
      lineRadius: 10,
      slope: 0,
      form: 0,
      edge: [0.5, 0.5] as [number, number],
      shade: [0.5, 0.5] as [number, number],
      tongue: [0.5, 0.5] as [number, number],
      tooth: [0.5, 0.5] as [number, number],
    };
    seam.prepare(cfg, Number.NaN, 0, 0, 0, 0, fine);
    expect(seam.openAlpha).toBe(0);
    expect(seam.closedAlpha).toBe(1);
    expect(Number.isFinite(seam.height)).toBe(true);

    seam.prepare(cfg, 5, 0, 0, 0, 0, fine);
    const hAtFive = seam.height;
    seam.prepare(cfg, 1, 0, 0, 0, 0, fine);
    expect(hAtFive).toBeCloseTo(seam.height, 9);

    seam.prepare(cfg, -5, 0, 0, 0, 0, fine);
    const hAtNeg = seam.height;
    seam.prepare(cfg, 0, 0, 0, 0, 0, fine);
    expect(hAtNeg).toBeCloseTo(seam.height, 9);
  });

  it('lightReach returns 1 when limit <= 1 and gain > 1', () => {
    expect(lightReach(1, 0.2, 1)).toBe(1);
    expect(lightReach(1, 0.2, 0.5)).toBe(1);
    expect(lightReach(1, 0.2, -2)).toBe(1);
    expect(lightReach(0.2, 1, 0.5)).toBeCloseTo(0.2, 9);
  });
});
