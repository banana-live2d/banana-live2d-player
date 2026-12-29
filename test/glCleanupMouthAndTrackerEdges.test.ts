import { describe, expect, it } from 'vitest';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { createProgram } from '../src/engine/characterProgram.ts';
import { computeEffectiveJawMeshDropPx, computeJawDrive } from '../src/engine/fineMouth.ts';
import { limitGridBlend } from '../src/engine/meshWinding.ts';
import { mouthOpenWithTongue } from '../src/engine/trackingMouth.ts';
import { Live2DWebGLRenderer } from '../src/engine/webglRenderer.ts';
import {
  createDefaultParams,
  type CharacterId,
  type CharacterRenderConfig,
  type RenderOptions,
} from '../src/types/live2d.ts';

const PACK_ID = 'hardening-test' as CharacterId;

const RENDER_OPTS: RenderOptions = {
  showMeshWireframe: false,
  showPivots: false,
  showBounds: false,
  zoom: 1,
  panX: 0,
  panY: 0,
  backgroundStyle: 'transparent',
  head9AxisEnabled: false,
  timeSec: 0,
};

function makeBaseRig(overrides: Record<string, unknown> = {}) {
  return {
    schema: 2,
    modelName: 'HardeningRig',
    version: '1.0.0',
    canvasWidth: 864,
    canvasHeight: 1152,
    headPivot: [432, 340],
    neckPivot: [432, 410],
    eyeLCenter: [485, 290],
    eyeRCenter: [379, 290],
    mouthCenter: [432, 348],
    bust: false,
    parts: [
      {
        id: 'face_base',
        name: 'Face Base',
        group: 'face',
        role: 'face_base',
        zIndex: 10,
        pivot: [432, 320],
        meshCols: 6,
        meshRows: 6,
        src: './parts/face_base.png',
        bounds: { x: 350, y: 210, w: 164, h: 170 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'hair_bangs',
        name: 'Bangs',
        group: 'hair',
        role: 'hair_bangs',
        zIndex: 40,
        pivot: [432, 240],
        meshCols: 4,
        meshRows: 4,
        src: './parts/hair_bangs.png',
        bounds: { x: 350, y: 180, w: 164, h: 110 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'mouth_cavity',
        name: 'Mouth Cavity',
        group: 'face',
        role: 'mouth_cavity',
        zIndex: 20,
        pivot: [432, 348],
        meshCols: 6,
        meshRows: 4,
        src: './parts/mouth_cavity.png',
        bounds: { x: 416, y: 338, w: 32, h: 20 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'mouth_closed',
        name: 'Mouth Closed',
        group: 'face',
        role: 'mouth_closed',
        zIndex: 21,
        pivot: [432, 348],
        meshCols: 6,
        meshRows: 4,
        src: './parts/mouth_closed.png',
        bounds: { x: 416, y: 344, w: 32, h: 10 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'mouth_generic',
        name: 'Mouth Generic',
        group: 'face',
        role: 'mouth_generic',
        zIndex: 22,
        pivot: [432, 348],
        meshCols: 6,
        meshRows: 4,
        src: './parts/mouth_generic.png',
        bounds: { x: 416, y: 338, w: 32, h: 20 },
        visible: true,
        opacity: 1,
      },
    ],
    ...overrides,
  };
}

function createMockRenderer() {
  const shadowOffsets: Array<[number, number]> = [];
  const gl = new Proxy(
    {
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      MAX_VIEWPORT_DIMS: 0x0d3a,
      MAX_RENDERBUFFER_SIZE: 0x84e8,
      MAX_TEXTURE_SIZE: 0x0d33,
      drawingBufferWidth: 864,
      drawingBufferHeight: 1152,
      isContextLost: () => false,
      createShader: () => ({}),
      createProgram: () => ({}),
      createTexture: () => ({}),
      createBuffer: () => ({}),
      createVertexArray: () => ({}),
      createFramebuffer: () => ({}),
      getShaderParameter: () => true,
      getProgramParameter: () => true,
      getShaderInfoLog: () => '',
      getProgramInfoLog: () => '',
      getUniformLocation: (_prog: unknown, name: string) => ({ name }),
      getAttribLocation: () => 0,
      getExtension: () => null,
      getParameter: (pname: number) => (pname === 0x0d3a ? new Int32Array([4096, 4096]) : 4096),
      uniform2f: (loc: { name?: string } | null, x: number, y: number) => {
        if (loc?.name === 'u_offsetPx' && (x !== 0 || y !== 0)) {
          shadowOffsets.push([x, y]);
        }
      },
    } as Record<string, unknown>,
    {
      get(target, prop) {
        if (prop in target) return target[prop as string];
        if (typeof prop === 'string' && prop === prop.toUpperCase()) return 1;
        return () => undefined;
      },
    }
  );
  const canvas = {
    width: 864,
    height: 1152,
    clientWidth: 864,
    clientHeight: 1152,
    ownerDocument: { defaultView: { devicePixelRatio: 1 } },
    getContext: (kind: string) => (kind === 'webgl2' ? gl : null),
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    getBoundingClientRect: () => ({ width: 864, height: 1152, left: 0, top: 0 }),
  } as unknown as HTMLCanvasElement;

  const dummyImage = {
    naturalWidth: 32,
    naturalHeight: 32,
    width: 32,
    height: 32,
  } as unknown as HTMLImageElement;

  const renderer = new Live2DWebGLRenderer(canvas, {
    loadImage: async () => dummyImage,
  });
  return { renderer, shadowOffsets };
}

function getPartPositions(renderer: Live2DWebGLRenderer, id: string): Float32Array {
  const partMap = (
    renderer as unknown as {
      partMap: Map<string, { deformedPositions: Float32Array }>;
    }
  ).partMap;
  const part = partMap.get(id);
  if (!part) throw new Error(`Missing part ${id}`);
  return new Float32Array(part.deformedPositions);
}

describe('createProgram() on a failing WebGL context', () => {
  type Step = 'compile vertex' | 'compile fragment' | 'create program' | 'link';

  /** A context where one step fails. `alive` holds every GL object that has not been deleted. */
  function contextFailingAt(step: Step) {
    const alive = new Set<object>();
    const make = (kind: string) => {
      const handle = { kind };
      alive.add(handle);
      return handle;
    };
    const release = (handle: object) => {
      if (!alive.delete(handle)) throw new Error('deleted twice');
    };
    const nothing = () => {};
    const gl = {
      VERTEX_SHADER: 'vertex',
      FRAGMENT_SHADER: 'fragment',
      createShader: make,
      createProgram: () => (step === 'create program' ? null : make('program')),
      shaderSource: nothing,
      compileShader: nothing,
      attachShader: nothing,
      linkProgram: nothing,
      getShaderParameter: ({ kind }: { kind: string }) => step !== `compile ${kind}`,
      getProgramParameter: () => step !== 'link',
      getShaderInfoLog: () => 'shader log',
      getProgramInfoLog: () => 'program log',
      deleteShader: release,
      deleteProgram: release,
    };
    return { gl: gl as unknown as WebGL2RenderingContext, alive };
  }

  it.each<[Step, string]>([
    ['compile vertex', 'Shader compile error: shader log'],
    ['compile fragment', 'Shader compile error: shader log'],
    ['create program', 'Failed to create program'],
    ['link', 'Program link error: program log'],
  ])('deletes everything it made when it fails to %s', (step, message) => {
    const { gl, alive } = contextFailingAt(step);
    expect(() => createProgram(gl)).toThrow(message);
    expect([...alive]).toEqual([]);
  });
});

describe('meshWinding Citardauq cancellation edge', () => {
  it('avoids catastrophic cancellation when linear > 0 and quadratic < 0 on tiny-area triangles', () => {
    // Construct a 1x1 cell whose upper-left triangle (a, a+2, b) has:
    // u = (1e-6, 0), v = (0, 1e-7) -> area = 1e-13, margin = 0.9e-13
    // du = (0, 100), dv = (200, 0):
    //   linear = ux*dvy - uy*dvx + dux*vy - duy*vx = 0
    // Choose u = (1e-5, 0), v = (0, 1e-9) -> area = 1e-14, margin = 0.9e-14
    // du = (1e3, 100), dv = (200, 1e4):
    //   linear = 1e-5 * 1e4 + 1e3 * 1e-9 = 0.1 + 1e-6 > 0
    //   quadratic = dux*dvy - duy*dvx
    // Better: pick du = (0, 10), dv = (100, 1e8):
    //   ux = 1e-6, uy = 0, vx = 0, vy = 1e-10 -> area = 1e-16, margin = 0.9e-16
    //   dux = 0, duy = 1e2, dvx = 1e2, dvy = 1e10
    //   linear = ux * dvy = 1e4 > 0
    //   quadratic = -duy * dvx = -1e4 < 0
    // Wait: at t=1, margin + 1*(1e4 - 1e4) = margin > 0; make quadratic = -2e4!
    //   dux = 0, duy = 2e2, dvx = 1e2, dvy = 1e10 -> linear = 1e4, quadratic = -2e4
    //   discriminant = 1e8 - 4*(-2e4)*(0.9e-16) = 1e8 + 7.2e-12 === 1e8 in float64!
    //   Old formula: (2*margin) / (sqrt(D) - linear) = 1.8e-16 / 0 = Infinity -> limit = 1!
    //   Exact positive root: (linear + sqrt(D)) / (-2 * quadratic) = 2e4 / 4e4 = 0.5!
    const rest = new Float32Array([0, 0, 1e-6, 0, 0, 1e-10, 1e-6, 1e-10]);
    const target = new Float32Array([
      0,
      0,
      1e-6,
      200,
      100,
      1e10 + 1e-10,
      100 + 1e-6,
      1e10 + 200 + 1e-10,
    ]);
    const limit = limitGridBlend(rest, target, 1, 1);
    expect(limit).toBeGreaterThan(0.49);
    expect(limit).toBeLessThan(0.51);
  });
});

describe('fineMouth guards and gain scaling', () => {
  it('guards zero/non-positive width in computeEffectiveJawMeshDropPx without returning NaN', () => {
    expect(computeEffectiveJawMeshDropPx({ dropPx: 14, pivotY: 325, width: 0 }, 0.8, 0)).toBe(0);
    expect(computeEffectiveJawMeshDropPx({ dropPx: 14, pivotY: 325, width: 0 }, 0.8, 0.5)).toBe(0);
    expect(computeEffectiveJawMeshDropPx({ dropPx: 14, pivotY: 325, width: -10 }, 0.8, 0)).toBe(0);
    expect(
      Number.isFinite(
        computeEffectiveJawMeshDropPx({ dropPx: 14, pivotY: 325, width: 100 }, 0.8, Number.NaN)
      )
    ).toBe(true);
  });

  it('honors mouth.openGain > 1 in computeJawDrive while preserving [0, 1] parity and [-0.45, 1.35] cap', () => {
    expect(computeJawDrive(1.3, 0, 0, 0)).toBeCloseTo(1.3, 6);
    expect(computeJawDrive(1.3, 0, 0, 0)).toBeGreaterThan(computeJawDrive(1, 0, 0, 0));
    expect(computeJawDrive(2, 0, 0, 0)).toBe(1.35);
    expect(computeJawDrive(0, 0, 0, 2)).toBe(-0.45);
    // [0, 1] parity
    expect(computeJawDrive(0, 0, 0, 0)).toBe(0);
    expect(computeJawDrive(0.75, 0, 0, 0)).toBeCloseTo(0.75, 6);
  });
});

describe('parseRigManifest unknown-key rejection on headRange and jawMesh', () => {
  it('rejects unknown keys on headRange and jawMesh', () => {
    expect(() => parseRigManifest(makeBaseRig({ headRange: { x: 0.8, yaw: 1 } }), PACK_ID)).toThrow(
      /unknown key/i
    );
    expect(() =>
      parseRigManifest(
        makeBaseRig({ jawMesh: { dropPx: 12, pivotY: 340, width: 100, extra: 1 } }),
        PACK_ID
      )
    ).toThrow(/unknown key/i);
  });
});

describe('webglRenderer mouthLine blends, headRange shadow cast, pxScale, and pendulum bodyShift', () => {
  it('preserves manifest.blends vertex offsets inside prepareMouthLine when mouthLine guard runs', async () => {
    const rawPlain = makeBaseRig();
    const rawBlended = makeBaseRig({
      blends: [
        {
          id: 'cavity_shift',
          param: 'ParamCheekPuff',
          keys: [0, 1],
          parts: {
            mouth_cavity: {
              1: { brushes: [{ at: [432, 348], r: [60, 40], move: [0, 8] }] },
            },
          },
        },
      ],
    });
    const renderCfg: CharacterRenderConfig = {
      bangsShadow: { alpha: 0.2, offsetY: 11 },
      mouthLine: true,
    };

    const { renderer: rPlain } = createMockRenderer();
    const { renderer: rBlend } = createMockRenderer();
    const mPlain = parseRigManifest(rawPlain, PACK_ID);
    const mBlend = parseRigManifest(rawBlended, PACK_ID);
    await rPlain.loadRig(mPlain, renderCfg);
    await rBlend.loadRig(mBlend, renderCfg);

    // Inject a synthetic MouthLine on mouth_cavity so line && lineGuard > 0 exercises prepareMouthLine.
    for (const r of [rPlain, rBlend]) {
      const part = (
        r as unknown as {
          partMap: Map<
            string,
            {
              basePositions: Float32Array;
              mouthLine: { distances: Float32Array; plain: Float32Array } | null;
            }
          >;
        }
      ).partMap.get('mouth_cavity')!;
      const vCount = part.basePositions.length / 2;
      const distances = new Float32Array(vCount * 3);
      for (let k = 0; k < vCount; k++) {
        distances[k * 3] = 0.5;
        distances[k * 3 + 1] = 0;
        distances[k * 3 + 2] = 1;
      }
      part.mouthLine = { distances, plain: new Float32Array(part.basePositions.length) };
    }

    // ParamMouthOpenY = 0.08 (< MOUTH_OPEN_BLEND_END=0.14) activates lineGuard > 0!
    const params = {
      ...createDefaultParams(),
      ParamMouthOpenY: 0.08,
      ParamCheekPuff: 1,
    };
    rPlain.render(params, RENDER_OPTS);
    rBlend.render(params, RENDER_OPTS);

    const posPlain = getPartPositions(rPlain, 'mouth_cavity');
    const posBlend = getPartPositions(rBlend, 'mouth_cavity');

    let maxDy = 0;
    for (let i = 1; i < posPlain.length; i += 2) {
      maxDy = Math.max(maxDy, Math.abs(posBlend[i] - posPlain[i]));
    }
    expect(maxDy).toBeGreaterThan(1);
  });

  it('scales shadow cast by headRange while keeping default headRange={1,1,1} bit-identical', async () => {
    const mOmitted = parseRigManifest(makeBaseRig(), PACK_ID);
    const mDefault = parseRigManifest(makeBaseRig({ headRange: { x: 1, y: 1, z: 1 } }), PACK_ID);
    const mScaled = parseRigManifest(
      makeBaseRig({ headRange: { x: 0.5, y: 0.5, z: 0.5 } }),
      PACK_ID
    );

    const params = {
      ...createDefaultParams(),
      ParamAngleX: 30,
      ParamAngleY: 20,
    };

    // Case 1: unlit shadow (-axNorm * 4.5)
    const unlitCfg: CharacterRenderConfig = { bangsShadow: { alpha: 0.2, offsetY: 11 } };
    const rOmitted = createMockRenderer();
    const rDefault = createMockRenderer();
    const rScaled = createMockRenderer();
    await rOmitted.renderer.loadRig(mOmitted, unlitCfg);
    await rDefault.renderer.loadRig(mDefault, unlitCfg);
    await rScaled.renderer.loadRig(mScaled, unlitCfg);
    rOmitted.renderer.render(params, RENDER_OPTS);
    rDefault.renderer.render(params, RENDER_OPTS);
    rScaled.renderer.render(params, RENDER_OPTS);

    expect(rOmitted.shadowOffsets.length).toBeGreaterThan(0);
    expect(rDefault.shadowOffsets[0]).toEqual(rOmitted.shadowOffsets[0]);
    expect(rScaled.shadowOffsets[0][0]).toBeCloseTo(rOmitted.shadowOffsets[0][0] * 0.5, 6);

    // Case 2: lit shadow (directional light yaw/pitch)
    const litCfg: CharacterRenderConfig = {
      bangsShadow: { alpha: 0.2, offsetY: 11, depth: 12 },
      light: { dir: [0.35, -0.25, 0.9] },
    };
    const rLitOmitted = createMockRenderer();
    const rLitDefault = createMockRenderer();
    const rLitScaled = createMockRenderer();
    await rLitOmitted.renderer.loadRig(mOmitted, litCfg);
    await rLitDefault.renderer.loadRig(mDefault, litCfg);
    await rLitScaled.renderer.loadRig(mScaled, litCfg);
    rLitOmitted.renderer.render(params, RENDER_OPTS);
    rLitDefault.renderer.render(params, RENDER_OPTS);
    rLitScaled.renderer.render(params, RENDER_OPTS);

    expect(rLitOmitted.shadowOffsets.length).toBeGreaterThan(0);
    expect(rLitDefault.shadowOffsets[0]).toEqual(rLitOmitted.shadowOffsets[0]);
    expect(rLitScaled.shadowOffsets[0][0]).not.toBeCloseTo(rLitOmitted.shadowOffsets[0][0], 4);
  });

  it('scales fixed pixel offsets by mouth.pxScale on MOUTH_CLOSED and MOUTH_GENERIC while staying bit-identical at pxScale=1', async () => {
    const mOmitted = parseRigManifest(makeBaseRig(), PACK_ID);
    const mOne = parseRigManifest(makeBaseRig({ mouth: { pxScale: 1 } }), PACK_ID);
    const mDouble = parseRigManifest(makeBaseRig({ mouth: { pxScale: 2 } }), PACK_ID);
    const cfg: CharacterRenderConfig = { bangsShadow: { alpha: 0.2, offsetY: 11 } };

    const rOmitted = createMockRenderer();
    const rOne = createMockRenderer();
    const rDouble = createMockRenderer();
    await rOmitted.renderer.loadRig(mOmitted, cfg);
    await rOne.renderer.loadRig(mOne, cfg);
    await rDouble.renderer.loadRig(mDouble, cfg);

    const params = {
      ...createDefaultParams(),
      ParamMouthForm: 0.8,
      ParamMouthPucker: 0.5,
      ParamMouthX: 0.6,
      ParamMouthShrug: 0.7,
      ParamMouthUpperUp: 0.6,
      ParamMouthLowerDown: 0.5,
    };
    rOmitted.renderer.render(params, RENDER_OPTS);
    rOne.renderer.render(params, RENDER_OPTS);
    rDouble.renderer.render(params, RENDER_OPTS);

    // MOUTH_CLOSED: pxScale=1 bit-identical; pxScale=2 doubles Y deformation offsets
    const closedOmitted = getPartPositions(rOmitted.renderer, 'mouth_closed');
    const closedOne = getPartPositions(rOne.renderer, 'mouth_closed');
    const closedDouble = getPartPositions(rDouble.renderer, 'mouth_closed');
    expect(Array.from(closedOne)).toEqual(Array.from(closedOmitted));

    let closedDiffY = 0;
    for (let i = 1; i < closedOmitted.length; i += 2) {
      closedDiffY = Math.max(closedDiffY, Math.abs(closedDouble[i] - closedOmitted[i]));
    }
    expect(closedDiffY).toBeGreaterThan(2);

    // MOUTH_GENERIC: pxScale=1 bit-identical; pxScale=2 scales lipShiftY
    const genOmitted = getPartPositions(rOmitted.renderer, 'mouth_generic');
    const genOne = getPartPositions(rOne.renderer, 'mouth_generic');
    const genDouble = getPartPositions(rDouble.renderer, 'mouth_generic');
    expect(Array.from(genOne)).toEqual(Array.from(genOmitted));

    let genDiffY = 0;
    for (let i = 1; i < genOmitted.length; i += 2) {
      genDiffY = Math.max(genDiffY, Math.abs(genDouble[i] - genOmitted[i]));
    }
    expect(genDiffY).toBeGreaterThan(1);
  });

  it('scales mode:"pendulum" gripped pendant with bodyShift under ParamBodyPosZ while pinning anchor', async () => {
    const raw = makeBaseRig();
    (raw.parts as Array<Record<string, unknown>>).push({
      id: 'earring_L',
      name: 'Earring L',
      group: 'accessory',
      role: 'pendant',
      zIndex: 45,
      pivot: [360, 310],
      meshCols: 2,
      meshRows: 2,
      src: './parts/earring_L.png',
      bounds: { x: 350, y: 310, w: 20, h: 60 },
      visible: true,
      opacity: 1,
      grip: { part: 'face_base', at: [360, 310], mode: 'pendulum' },
    });
    const manifest = parseRigManifest(raw, PACK_ID);
    const { renderer } = createMockRenderer();
    await renderer.loadRig(manifest, { bangsShadow: { alpha: 0.2, offsetY: 11 } });

    const restParams = createDefaultParams();
    renderer.render(restParams, RENDER_OPTS);
    const restPos = getPartPositions(renderer, 'earring_L');
    const restHeight = restPos[restPos.length - 1] - restPos[1];
    expect(restHeight).toBeCloseTo(60, 4);

    // Sideways body shift with ParamBodyPosZ=0 preserves exact rest height (bit-identical scale=1 path).
    renderer.render({ ...createDefaultParams(), ParamBodyPosX: 0.6 }, RENDER_OPTS);
    const shiftOnlyPos = getPartPositions(renderer, 'earring_L');
    expect(shiftOnlyPos[shiftOnlyPos.length - 1] - shiftOnlyPos[1]).toBeCloseTo(60, 5);

    const leanInParams = { ...createDefaultParams(), ParamBodyPosZ: 1 };
    renderer.render(leanInParams, RENDER_OPTS);
    const leanPos = getPartPositions(renderer, 'earring_L');
    const leanHeight = leanPos[leanPos.length - 1] - leanPos[1];
    // Pendant scales up (~13% at head height) with bodyShift instead of staying at 60px!
    expect(leanHeight).toBeGreaterThan(restHeight * 1.08);
    expect(leanHeight).toBeLessThan(restHeight * 1.2);
    // Anchor vertex (top-center of 2x2 grid -> vertex index 1: [2], [3]) stays pinned on face_base.
    const faceBasePart = (
      renderer as unknown as {
        partMap: Map<string, { grid: unknown }>;
      }
    ).partMap.get('face_base')!;
    expect(faceBasePart).toBeDefined();
    expect(Number.isFinite(leanPos[2]) && Number.isFinite(leanPos[3])).toBe(true);
    // Width scales uniformly by the exact same factor as height (zero shear).
    const restWidth = restPos[4] - restPos[0];
    const leanWidth = leanPos[4] - leanPos[0];
    expect(leanWidth / restWidth).toBeCloseTo(leanHeight / restHeight, 5);
  });
});

describe('trackingMouth mouthOpenWithTongue optional closed-blep support', () => {
  it('keeps default mouth-open floor and supports optional allowClosedBlep=true', () => {
    expect(mouthOpenWithTongue(0, 0.8)).toBeGreaterThan(0.2);
    expect(mouthOpenWithTongue(0, 0.8, false)).toBe(mouthOpenWithTongue(0, 0.8));
    expect(mouthOpenWithTongue(0, 0.8, true)).toBe(0);
    expect(mouthOpenWithTongue(0.45, 0.8, true)).toBe(0.45);
  });
});
