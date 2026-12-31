import { describe, expect, it, vi } from 'vitest';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { computeArkitMouthCheekParams } from '../src/engine/arkitMouthCheek.ts';
import { evalCubicWarpDeltaInto } from '../src/engine/bezierWarp.ts';
import {
  DEFAULT_JAW_DROP_PX,
  MouthDetail,
  computeEffectiveJawMeshDropPx,
  computeJawDrive,
  computeMouthOpenAlpha,
  computePoutBlend,
  computeRoundedMouthScaleX,
  computeRoundedMouthScaleY,
  computeRoundedVowelAmount,
  computeRoundedVowelLocalScales,
  computeSafeMouthCornerLiftPx,
  evalDefaultFaceExtraJawDeltaY,
  evalJawMeshDeltaY,
  mouthPoutCoverage,
  resolveJawMeshBottomY,
} from '../src/engine/fineMouth.ts';
import {
  hasGridFold,
  hasGridFoldInRegion,
  limitGridBlend,
  restoreGridWinding,
} from '../src/engine/meshWinding.ts';
import { Live2DWebGLRenderer } from '../src/engine/webglRenderer.ts';
import {
  EXPRESSION_PRESETS,
  VOWEL_PRESETS,
  createDefaultParams,
  type CharacterId,
  type CharacterRenderConfig,
  type ParamValues,
  type RenderOptions,
} from '../src/types/live2d.ts';

const PACK_ID = 'mouth-jaw-test' as CharacterId;

function makeSyntheticRig(overrides: Record<string, unknown> = {}) {
  return {
    schema: 2,
    modelName: 'MouthJawTest',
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
        zIndex: 10,
        pivot: [432, 320],
        meshCols: 8,
        meshRows: 8,
        src: './parts/face_base.png',
        bounds: { x: 350, y: 210, w: 164, h: 170 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'face_chin_shadow',
        name: 'Chin Shadow',
        group: 'face',
        role: 'face_extra',
        zIndex: 11,
        pivot: [432, 372],
        meshCols: 6,
        meshRows: 4,
        src: './parts/face_chin_shadow.png',
        bounds: { x: 396, y: 364, w: 72, h: 20 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'neck_shadow',
        name: 'Neck Shadow',
        group: 'body',
        role: 'neck_shadow',
        zIndex: 9,
        pivot: [432, 385],
        meshCols: 6,
        meshRows: 4,
        src: './parts/neck_shadow.png',
        bounds: { x: 396, y: 374, w: 72, h: 26 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'mouth_cavity',
        name: 'Mouth Cavity',
        group: 'face',
        zIndex: 20,
        pivot: [432, 348],
        meshCols: 8,
        meshRows: 6,
        src: './parts/mouth_cavity.png',
        bounds: { x: 416, y: 338, w: 32, h: 20 },
        visible: true,
        opacity: 1,
      },
      {
        id: 'mouth_closed',
        name: 'Mouth Closed',
        group: 'face',
        zIndex: 21,
        pivot: [432, 348],
        meshCols: 8,
        meshRows: 4,
        src: './parts/mouth_closed.png',
        bounds: { x: 416, y: 344, w: 32, h: 10 },
        visible: true,
        opacity: 1,
      },
    ],
    ...overrides,
  };
}

const POUT_PART = {
  id: 'mouth_pout',
  name: 'Mouth Pout',
  group: 'face',
  zIndex: 22,
  pivot: [432, 348],
  meshCols: 6,
  meshRows: 6,
  src: './parts/mouth_pout.png',
  bounds: { x: 420, y: 338, w: 24, h: 20 },
  visible: true,
  opacity: 1,
};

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

const BASE_RENDER_CFG: CharacterRenderConfig = {
  bangsShadow: { alpha: 0.2, offsetY: 11 },
};

function createMockRenderer() {
  const gl = new Proxy(
    {
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      drawingBufferWidth: 864,
      drawingBufferHeight: 1152,
      isContextLost: () => false,
      getShaderParameter: () => true,
      getProgramParameter: () => true,
      getShaderInfoLog: () => '',
      getProgramInfoLog: () => '',
      createShader: () => ({}),
      createProgram: () => ({}),
      createVertexArray: () => ({}),
      createBuffer: () => ({}),
      createTexture: () => ({}),
      createFramebuffer: () => ({}),
      getUniformLocation: () => ({}),
      getParameter: () => 4096,
      getExtension: () => null,
    },
    {
      get(target, prop) {
        if (prop in target) return target[prop as keyof typeof target];
        if (typeof prop === 'string' && prop === prop.toUpperCase()) return 1;
        return () => {};
      },
    }
  );
  const canvas = {
    width: 864,
    height: 1152,
    clientWidth: 864,
    clientHeight: 1152,
    ownerDocument: {
      defaultView: {
        devicePixelRatio: 1,
        addEventListener() {},
        removeEventListener() {},
      },
    },
    getContext: () => gl,
    addEventListener() {},
    removeEventListener() {},
  } as unknown as HTMLCanvasElement;

  const mockImage = () =>
    ({
      naturalWidth: 64,
      naturalHeight: 64,
      width: 64,
      height: 64,
    }) as unknown as HTMLImageElement;

  const renderer = new Live2DWebGLRenderer(canvas, {
    loadImage: async () => mockImage(),
  });
  return {
    renderer,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- inspecting internal renderer state in tests
    raw: renderer as unknown as any,
  };
}

describe('parseRigManifest boundary and backwards compatibility', () => {
  it('accepts headRange boundary 0.1 and still rejects < 0.1 or > 1.5', () => {
    const min = parseRigManifest(
      makeSyntheticRig({ headRange: { x: 0.1, y: 0.1, z: 0.1 } }),
      PACK_ID
    );
    expect(min.headRange).toEqual({ x: 0.1, y: 0.1, z: 0.1 });

    const max = parseRigManifest(
      makeSyntheticRig({ headRange: { x: 1.5, y: 1.5, z: 1.5 } }),
      PACK_ID
    );
    expect(max.headRange).toEqual({ x: 1.5, y: 1.5, z: 1.5 });

    expect(() => parseRigManifest(makeSyntheticRig({ headRange: { x: 0.099 } }), PACK_ID)).toThrow(
      /headRange/
    );
    expect(() => parseRigManifest(makeSyntheticRig({ headRange: { y: 1.51 } }), PACK_ID)).toThrow(
      /headRange/
    );
  });

  it('keeps jawMesh.bottomY optional (v0.10.0 backwards compatibility) and invalidates contentHash on mouthCenter[0] shift', () => {
    const noBottom = parseRigManifest(
      makeSyntheticRig({ jawMesh: { dropPx: 12, pivotY: 325, width: 120 } }),
      PACK_ID
    );
    expect(noBottom.jawMesh).toEqual({ dropPx: 12, pivotY: 325, width: 120 });
    expect(resolveJawMeshBottomY(noBottom.jawMesh!)).toBe(325 + 120 * 0.75);

    const moved = parseRigManifest(
      makeSyntheticRig({
        mouthCenter: [440, 348],
        jawMesh: { dropPx: 12, pivotY: 325, width: 120 },
      }),
      PACK_ID
    );
    expect(moved.contentHash).not.toBe(noBottom.contentHash);
  });
});

describe('closed-to-open ramp, pout coverage, and single-topology O/U shaping', () => {
  it('widens closed-to-open ramp to 0.03..0.14 while staying strictly 0 across tracker deadzones', () => {
    expect(computeMouthOpenAlpha(0)).toBe(0);
    expect(computeMouthOpenAlpha(0.03)).toBe(0);
    expect(computeMouthOpenAlpha(0.06)).toBeGreaterThan(0.1);
    expect(computeMouthOpenAlpha(0.085)).toBeCloseTo(0.5, 6);
    expect(computeMouthOpenAlpha(0.14)).toBe(1);
    expect(computeMouthOpenAlpha(Number.NaN)).toBe(0);

    for (const profile of ['webcam', 'iphone'] as const) {
      const deadzone = profile === 'webcam' ? 0.04 : 0.055;
      const atDeadzone = computeArkitMouthCheekParams({
        profile,
        blendShapes: { jawOpen: deadzone },
        calibratedJawOpen: 0,
        mouthSensitivity: 1,
        mirror: false,
      });
      expect(computeMouthOpenAlpha(atDeadzone.mouthOpenY)).toBe(0);
    }
  });

  it('shapes single-topology O/U into balanced ovals and damps negative mouthForm corner droop without pinching', () => {
    const byId = new Map(VOWEL_PRESETS.map((v) => [v.id, v.params]));
    const detail = new MouthDetail();
    const scratch = new Float64Array(3);

    // Non-rounded vowels stay bit-identical
    for (const id of ['REST', 'A', 'I', 'E'] as const) {
      const p = byId.get(id)!;
      const open = p.ParamMouthOpenY ?? 0;
      const form = p.ParamMouthForm ?? 0;
      const funnel = p.ParamMouthFunnel ?? 0;
      const pucker = p.ParamMouthPucker ?? 0;
      expect(computeRoundedVowelAmount(funnel, pucker, 1)).toBe(0);
      const rawX = 0.86 + form * 0.28 - funnel * 0.32 - pucker * 0.38;
      expect(computeRoundedMouthScaleX(rawX, form, funnel, pucker, 0, 1)).toBe(rawX);
      const baseY = detail.set(open, funnel, pucker, 0, 0, 0, 0).heightScale;
      expect(computeRoundedMouthScaleY(baseY, funnel, pucker, 1)).toBe(baseY);
    }

    // O and U keep width >= 0.56 with oval proportions (O wider than U)
    const o = byId.get('O')!;
    const u = byId.get('U')!;
    const oOpen = o.ParamMouthOpenY ?? 0;
    const oForm = o.ParamMouthForm ?? 0;
    const oFunnel = o.ParamMouthFunnel ?? 0;
    const oPucker = o.ParamMouthPucker ?? 0;
    const uOpen = u.ParamMouthOpenY ?? 0;
    const uForm = u.ParamMouthForm ?? 0;
    const uFunnel = u.ParamMouthFunnel ?? 0;
    const uPucker = u.ParamMouthPucker ?? 0;
    const rawO = 0.86 + oForm * 0.28 - oFunnel * 0.32 - oPucker * 0.38;
    const rawU = 0.86 + uForm * 0.28 - uFunnel * 0.32 - uPucker * 0.38;
    const sxO = computeRoundedMouthScaleX(rawO, oForm, oFunnel, oPucker, 0, 1);
    const sxU = computeRoundedMouthScaleX(rawU, uForm, uFunnel, uPucker, 0, 1);
    const syO = computeRoundedMouthScaleY(
      detail.set(oOpen, oFunnel, oPucker, 0, 0, 0, 0).heightScale,
      oFunnel,
      oPucker,
      1
    );
    const syU = computeRoundedMouthScaleY(
      detail.set(uOpen, uFunnel, uPucker, 0, 0, 0, 0).heightScale,
      uFunnel,
      uPucker,
      1
    );
    expect(sxO).toBeGreaterThanOrEqual(0.56);
    expect(sxU).toBeGreaterThanOrEqual(0.56);
    expect(sxO).toBeGreaterThan(sxU);
    expect(syO / sxO).toBeLessThan(1.7);
    expect(syU / sxU).toBeLessThan(1.7);

    // Local oval shaping widens midline, tucks corners, damps negative mouthForm droop
    const mid = [...computeRoundedVowelLocalScales(0.64, 0.96, -0.35, 0.5, 0.5, 1, scratch)];
    const top = [...computeRoundedVowelLocalScales(0.64, 0.96, -0.35, 0.5, 0, 1, scratch)];
    const corner = [...computeRoundedVowelLocalScales(0.64, 0.96, -0.35, 0, 0.5, 1, scratch)];
    expect(mid[0]).toBeGreaterThan(top[0]);
    expect(corner[1]).toBeLessThan(mid[1]);
    expect(corner[2]).toBeLessThan(0.35);

    // Safe corner lift caps extreme frown+press on tiny 12px mouths while keeping drawn presets at 4.2px
    const tightY = detail.set(0.1, 0, 0, 1, 0, 0, 0).heightScale;
    expect(computeSafeMouthCornerLiftPx(-1, 12, tightY, 1)).toBeCloseTo(tightY * 12 * 1.1, 6);
    for (const preset of EXPRESSION_PRESETS) {
      const open = preset.params.ParamMouthOpenY ?? 0;
      if (computeMouthOpenAlpha(open) > 0.004) {
        const y = detail.set(
          open,
          preset.params.ParamMouthFunnel ?? 0,
          preset.params.ParamMouthPucker ?? 0,
          preset.params.ParamMouthPress ?? 0,
          preset.params.ParamMouthShrug ?? 0,
          preset.params.ParamMouthUpperUp ?? 0,
          preset.params.ParamMouthLowerDown ?? 0
        ).heightScale;
        expect(computeSafeMouthCornerLiftPx(preset.params.ParamMouthForm ?? 0, 15, y, 1)).toBe(4.2);
      }
    }
  });

  it('evaluates mouthPoutCoverage with angleOpacity and clipBy awareness', () => {
    const pout = {
      meta: {
        visible: true,
        opacity: 1,
        angleOpacity: { x: { minOpacity: 0, maxOpacity: 1, fadeOutStart: 10, fadeOutEnd: 20 } },
        clipBy: 'face_base',
      },
    };
    expect(mouthPoutCoverage([pout], 10, 0, true, () => true)).toBe(1);
    expect(mouthPoutCoverage([pout], 15, 0, true, () => true)).toBeCloseTo(0.5, 6);
    expect(mouthPoutCoverage([pout], 20, 0, true, () => true)).toBe(0);
    expect(mouthPoutCoverage([pout], 10, 0, true, () => false)).toBe(0);
    // Inverted clip mask stays visible when mask is hidden
    expect(
      mouthPoutCoverage([{ meta: { ...pout.meta, clipInvert: true } }], 10, 0, true, () => false)
    ).toBe(1);
    expect(computePoutBlend(0.95, 1, false)).toBe(0);
  });
});

describe('jaw coupling, FACE_EXTRA default Bezier parity, and below-chin taper', () => {
  it('couples fMouthFunnel into jaw drive and tapers smoothly past jawMesh.bottomY without inverting', () => {
    expect(computeJawDrive(0, 0, 0, 0)).toBe(0);
    expect(computeJawDrive(1, 0, 0, 0) * DEFAULT_JAW_DROP_PX).toBeCloseTo(5.8, 6);
    expect(computeJawDrive(0, 0, 1, 0) * DEFAULT_JAW_DROP_PX).toBeCloseTo(2.4, 6);
    expect(computeJawDrive(0, 0, 0, 1) * DEFAULT_JAW_DROP_PX).toBeCloseTo(-2.2, 6);
    expect(computeJawDrive(0, 1, 0, 0)).toBeGreaterThan(0.2);
    expect(computeJawDrive(0.82, 0.95, 0, 0)).toBeGreaterThan(computeJawDrive(0.82, 0, 0, 0) + 0.2);

    const jm = { dropPx: 14, pivotY: 325, width: 120, bottomY: 380 };
    const drop = computeEffectiveJawMeshDropPx(jm, computeJawDrive(0.82, 0.95, 0, 0));
    expect(drop).toBeGreaterThan(14);
    // Above pivot and outside width: strictly 0
    expect(evalJawMeshDeltaY(432, 325, 432, jm, drop)).toBe(0);
    expect(evalJawMeshDeltaY(432 - 60, 380, 432, jm, drop)).toBe(0);
    // Chin & hold band just below bottomY stay locked
    expect(evalJawMeshDeltaY(432, 380, 432, jm, drop)).toBeCloseTo(drop, 6);
    expect(evalJawMeshDeltaY(432, 390, 432, jm, drop)).toBeCloseTo(drop, 6);
    // Mid-taper fades smoothly and far below chin returns to 0 (no clamping ty=1 forever)
    const midFade = evalJawMeshDeltaY(432, 430, 432, jm, drop);
    expect(midFade).toBeGreaterThan(0);
    expect(midFade).toBeLessThan(drop);
    expect(evalJawMeshDeltaY(432, 500, 432, jm, drop)).toBe(0);

    // Strictly monotonic vertically for max drop and max shrug
    for (const drive of [1.35, -0.45]) {
      const d = computeEffectiveJawMeshDropPx({ ...jm, dropPx: 80 }, drive);
      let prevY = -Infinity;
      for (let y = 320; y <= 500; y += 2) {
        const nextY = y + evalJawMeshDeltaY(432, y, 432, { ...jm, dropPx: 80 }, d);
        expect(nextY).toBeGreaterThan(prevY);
        prevY = nextY;
      }
    }
  });

  it('matches FACE_BASE cubic Bezier jaw warp for FACE_EXTRA when jawMesh is omitted', () => {
    const faceBounds = { x: 350, y: 210, w: 164, h: 170 };
    const jawDrop = computeJawDrive(0.82, 0.95, 0, 0) * DEFAULT_JAW_DROP_PX;
    const zeroDx = new Float32Array(16);
    const jawDy = new Float32Array(16);
    jawDy[13] = jawDrop;
    jawDy[14] = jawDrop;
    const warpOut = new Float32Array(2);

    for (const u of [0.15, 0.5, 0.85]) {
      for (const v of [0.2, 0.7, 1.0]) {
        const x = faceBounds.x + u * faceBounds.w;
        const y = faceBounds.y + v * faceBounds.h;
        evalCubicWarpDeltaInto(u, v, zeroDx, jawDy, warpOut);
        expect(evalDefaultFaceExtraJawDeltaY(x, y, faceBounds, jawDrop)).toBeCloseTo(warpOut[1], 5);
      }
    }
    // Below-chin hold + smooth taper
    expect(evalDefaultFaceExtraJawDeltaY(432, 390, faceBounds, jawDrop)).toBeCloseTo(
      0.75 * jawDrop,
      5
    );
    expect(evalDefaultFaceExtraJawDeltaY(432, 520, faceBounds, jawDrop)).toBe(0);
  });
});

describe('meshWinding pure math', () => {
  const square = Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1);

  it('allows a quarter turn whose interpolated triangles retain at least half their area', () => {
    // The signed area ratio is (1 - t)^2 + t^2, so the interior minimum is safe.
    const quarterTurn = Float32Array.of(1, 0, 1, 1, 0, 0, 0, 1);
    expect(limitGridBlend(square, quarterTurn, 1, 1)).toBe(1);
  });

  it('releases a tangential area limit continuously as the minimum clears the floor', () => {
    const rest = square.map((v) => 5 * v);
    // At y = 3 the area is (5 - 9t)^2 + (3t)^2, touching 10% at t = 1/2.
    const weight = (y: number) =>
      limitGridBlend(rest, Float32Array.of(0, 0, -4, y, -y, -4, -4 - y, y - 4), 1, 1);
    expect(weight(3)).toBeCloseTo(0.5, 6);
    expect(weight(3.00001)).toBeCloseTo(weight(3), 3);
    expect(weight(3.5)).toBeGreaterThan(weight(3));
  });

  it('prevents inverted triangles via Citardauq root & local area-gradient relaxation without disturbing pre-existing folds', () => {
    expect(
      limitGridBlend(
        square,
        square.map((v) => v + 10),
        1,
        1
      )
    ).toBe(1);

    // 180-degree rotation collapses halfway even though endpoints are valid
    const rotated = square.map((v) => 1 - v);
    expect(hasGridFold(rotated, 1, 1)).toBe(false);
    expect(limitGridBlend(square, rotated, 1, 1)).toBeCloseTo((1 - Math.sqrt(0.1)) / 2, 6);

    // Local relaxation fixes a folded cell while keeping far edges & pre-existing folds untouched
    const ref = Float32Array.of(0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1);
    const posed = ref.map((v, i) => (i % 2 ? v + 3 : v));
    posed[1] = 4.1;
    expect(hasGridFold(posed, 2, 1)).toBe(true);
    restoreGridWinding(ref, posed, 2, 1);
    expect(hasGridFold(posed, 2, 1)).toBe(false);
    expect([posed[5], posed[11]]).toEqual([3, 4]);

    // Region check skips foreshortened cells (area > 0) and folds outside the region
    const foreshortened = square.map((v, i) => (i % 2 ? v * 0.15 : v));
    expect(hasGridFold(foreshortened, 1, 1, square)).toBe(true);
    expect(hasGridFoldInRegion(foreshortened, square, 1, 1, 0, 1, 0, 1)).toBe(false);
    expect(hasGridFoldInRegion(posed, ref, 2, 1, 1, 2, 0, 1)).toBe(false);
  });
});

describe('Live2DWebGLRenderer runtime: O/U continuity, jaw lockstep, guardJaw perf, deferredMouth skip, and rest parity', () => {
  it('keeps O/U height & width continuous across pucker 0.14..0.16 with NO step > 0.05px even with mouthLine', async () => {
    const { renderer, raw } = createMockRenderer();
    try {
      const rig = parseRigManifest(makeSyntheticRig(), PACK_ID);
      await renderer.loadRig(rig, { ...BASE_RENDER_CFG, mouthLine: true });
      const rest = createDefaultParams();
      renderer.render(rest, RENDER_OPTS);

      const cavity = raw.partMap.get('mouth_cavity');
      const alphaData = Uint8Array.from({ length: 64 * 64 }, (_, i) =>
        Math.hypot(((i % 64) - 31.5) / 25, ((i >> 6) - 31.5) / 19) <= 1 ? 255 : 0
      );
      cavity.alpha = { w: 64, h: 64, data: alphaData };
      renderer.updatePartGeometry(cavity.meta.id, cavity.meta.bounds, cavity.meta.pivot);

      // Sweep pucker finely across 0.14..0.16 (0.001 step) — catches the old #368 0.43px lineGuard pop
      for (const [open, form] of [
        [0.5, 0],
        [0.4, -0.35],
      ] as const) {
        let prev: Float32Array | null = null;
        let maxJump = 0;
        for (let step = 140; step <= 160; step++) {
          const pucker = step / 1000;
          renderer.render(
            { ...rest, ParamMouthOpenY: open, ParamMouthForm: form, ParamMouthPucker: pucker },
            RENDER_OPTS
          );
          const cur = cavity.grid.positions.slice() as Float32Array;
          if (prev) {
            for (let j = 0; j < cur.length; j++) {
              const diff = Math.abs(cur[j] - prev[j]);
              if (diff > maxJump) maxJump = diff;
            }
          }
          prev = cur;
        }
        expect(maxJump).toBeLessThan(0.05);
      }

      // Intermediate puckers & full O/U stay completely fold-free
      for (const pucker of [0.5, 0.55, 0.6, 0.65]) {
        renderer.render(
          { ...rest, ParamMouthOpenY: 0.4, ParamMouthForm: -0.35, ParamMouthPucker: pucker },
          RENDER_OPTS
        );
        expect(hasGridFold(cavity.grid.positions, cavity.grid.cols, cavity.grid.rows)).toBe(false);
      }
      for (const id of ['U', 'O'] as const) {
        const vp = VOWEL_PRESETS.find((v) => v.id === id)!.params;
        for (const open of [0.05, 0.085, 0.14, vp.ParamMouthOpenY ?? 0]) {
          renderer.render({ ...rest, ...vp, ParamMouthOpenY: open }, RENDER_OPTS);
          expect(hasGridFold(cavity.grid.positions, cavity.grid.cols, cavity.grid.rows)).toBe(
            false
          );
        }
      }
    } finally {
      renderer.dispose();
    }
  });

  it('couples fMouthFunnel into jawMesh, moves FACE_BASE / FACE_EXTRA / NECK_SHADOW together, and keeps lipSeam untouched', async () => {
    const { renderer, raw } = createMockRenderer();
    try {
      const rest = createDefaultParams();
      const vowelO: ParamValues = { ...rest, ...VOWEL_PRESETS.find((v) => v.id === 'O')!.params };

      // 1. Default rig (no jawMesh): FACE_EXTRA moves in lockstep with FACE_BASE
      await renderer.loadRig(parseRigManifest(makeSyntheticRig(), PACK_ID));
      renderer.render(rest, RENDER_OPTS);
      const faceRest = renderer.getPartDeformedPositions('face_base')!.slice();
      const extraRest = renderer.getPartDeformedPositions('face_chin_shadow')!.slice();

      renderer.render(vowelO, RENDER_OPTS);
      const faceO = renderer.getPartDeformedPositions('face_base')!;
      const extraO = renderer.getPartDeformedPositions('face_chin_shadow')!;
      const maxFaceDrop = Math.max(
        ...Array.from(
          { length: faceO.length / 2 },
          (_, k) => faceO[k * 2 + 1] - faceRest[k * 2 + 1]
        )
      );
      const maxExtraDrop = Math.max(
        ...Array.from(
          { length: extraO.length / 2 },
          (_, k) => extraO[k * 2 + 1] - extraRest[k * 2 + 1]
        )
      );
      expect(maxExtraDrop).toBeGreaterThan(4);
      expect(Math.abs(maxExtraDrop - maxFaceDrop)).toBeLessThan(0.05);

      // 2. Rig WITH jawMesh (optional bottomY omitted too) + rolled head + neckJoin:
      //    FACE_BASE, FACE_EXTRA, and NECK_SHADOW move together, and funnel alone drives jaw drop.
      const jawRig = parseRigManifest(
        makeSyntheticRig({
          jawMesh: { dropPx: 14, pivotY: 325, width: 120, bottomY: 380 },
          faceTurn: { chinHeight: 0.98, neckJoin: [432, 380] },
        }),
        PACK_ID
      );
      await renderer.loadRig(jawRig);

      const measureChin = (paramsA: ParamValues, paramsB: ParamValues) => {
        const ids = ['face_base', 'face_chin_shadow', 'neck_shadow'] as const;
        renderer.render(paramsA, RENDER_OPTS);
        const posA = ids.map((id) => renderer.getPartDeformedPositions(id)!.slice());
        renderer.render(paramsB, RENDER_OPTS);
        return ids.map((id, idx) => {
          const base = renderer.getPartBasePositions(id)!;
          const def = renderer.getPartDeformedPositions(id)!;
          let best = 0;
          let bestDist = Infinity;
          for (let i = 0; i < base.length; i += 2) {
            const d = Math.hypot(base[i] - 432, base[i + 1] - 380);
            if (d < bestDist) {
              bestDist = d;
              best = i;
            }
          }
          return [def[best] - posA[idx][best], def[best + 1] - posA[idx][best + 1]] as const;
        });
      };

      // Funnel alone (mouthOpen=0, mouthFunnel=1) pulls jaw down
      const [funnelFace] = measureChin(rest, { ...rest, ParamMouthFunnel: 1 });
      expect(funnelFace[1]).toBeGreaterThan(2.5);

      // Rolled O vowel: FACE_EXTRA and NECK_SHADOW follow FACE_BASE within 1.5px
      const [faceMove, extraMove, neckMove] = measureChin(
        { ...rest, ParamAngleZ: 20 },
        { ...vowelO, ParamAngleZ: 20 }
      );
      expect(faceMove[0]).toBeLessThan(-2);
      expect(faceMove[1]).toBeGreaterThan(8);
      expect(Math.hypot(extraMove[0] - faceMove[0], extraMove[1] - faceMove[1])).toBeLessThan(1.5);
      expect(Math.hypot(neckMove[0] - faceMove[0], neckMove[1] - faceMove[1])).toBeLessThan(1.5);

      // 3. lipSeam rig keeps its own openAlpha ramp (0.025..0.112) unchanged
      const lipCfg: CharacterRenderConfig = {
        ...BASE_RENDER_CFG,
        lipSeam: {
          line: 'mouth_closed',
          cavity: 'mouth_cavity',
          lip: 'mouth_cavity',
          at: [432, 348],
          lineRadius: 12,
          radii: [14, 10],
          slope: 0,
          form: 0,
          edge: [0.5, 0.5],
          shade: [0.5, 0.5],
          tongue: [0.5, 0.5],
          tooth: [0.5, 0.5],
        },
      };
      await renderer.loadRig(parseRigManifest(makeSyntheticRig(), PACK_ID), lipCfg);
      renderer.render({ ...rest, ParamMouthOpenY: 0.085 }, RENDER_OPTS);
      // Default ramp gives 0.50 at 0.085; lipSeam ramp (0.025..0.112) is > 0.75 at 0.085
      expect(raw.fOpenAlpha).toBeGreaterThan(0.75);
    } finally {
      renderer.dispose();
    }
  });

  it('guardJaw costs zero at jawDrop===0, does NOT double deformPart on turned faceTurn silhouettes, and skips clean deferredMouthParts', async () => {
    const { renderer, raw } = createMockRenderer();
    try {
      const rest = createDefaultParams();
      const vowelO: ParamValues = { ...rest, ...VOWEL_PRESETS.find((v) => v.id === 'O')!.params };
      const turnedJawRig = parseRigManifest(
        makeSyntheticRig({
          jawMesh: { dropPx: 14, pivotY: 325, width: 120, bottomY: 380 },
          faceTurn: { chinHeight: 0.98 },
          parts: [
            ...makeSyntheticRig().parts,
            { ...POUT_PART, clipBy: 'face_base' },
            {
              id: 'hair_bangs',
              name: 'Bangs',
              group: 'hair',
              zIndex: 30,
              pivot: [432, 220],
              meshCols: 4,
              meshRows: 4,
              src: './parts/hair_bangs.png',
              bounds: { x: 360, y: 180, w: 144, h: 90 },
              visible: true,
              opacity: 1,
            },
          ],
        }),
        PACK_ID
      );
      await renderer.loadRig(turnedJawRig);

      // 1. At jawDrop === 0, guardJaw short-circuits immediately: every visible part deforms once.
      const deformSpy = vi.spyOn(raw, 'deformPart');
      renderer.render({ ...rest, ParamAngleX: 30 }, RENDER_OPTS);
      const visibleCount = raw.parts.filter(
        (pt: { meta: { visible: boolean } }) => pt.meta.visible
      ).length;
      expect(deformSpy).toHaveBeenCalledTimes(visibleCount);

      // 2. Turned faceTurn + Vowel O speech (foreshortened silhouette, NO genuine fold):
      //    guardJaw must NOT trigger a second deformPart pass on jaw layers!
      deformSpy.mockClear();
      renderer.render({ ...vowelO, ParamAngleX: 30, ParamAngleY: 20 }, RENDER_OPTS);
      expect(deformSpy).toHaveBeenCalledTimes(visibleCount);

      // 2b. When a genuine fold DOES occur inside the jaw influence region, guardJaw repairs it!
      const facePart = raw.partMap.get('face_base');
      const { positions: facePos, cols: fCols, rows: fRows } = facePart.grid;
      const basePos = facePart.basePositions as Float32Array;
      const stride = 2 * (fCols + 1);
      // Pick a cell inside the jaw influence box [372..492] x [325..380] and invert its top-left vertex
      let foldedCell = -1;
      for (let r = 0; r < fRows && foldedCell < 0; r++) {
        for (let c = 0; c < fCols && foldedCell < 0; c++) {
          const a = r * stride + c * 2;
          if (
            basePos[a] >= 400 &&
            basePos[a + 2] <= 464 &&
            basePos[a + 1] >= 335 &&
            basePos[a + stride + 1] <= 380
          ) {
            foldedCell = a;
          }
        }
      }
      expect(foldedCell).toBeGreaterThanOrEqual(0);
      facePos[foldedCell + 1] = facePos[foldedCell + stride + 1] + 5;
      expect(hasGridFoldInRegion(facePos, basePos, fCols, fRows, 372, 492, 325, 468)).toBe(true);
      deformSpy.mockClear();
      raw.guardJaw(facePart, { ...vowelO, ParamAngleX: 30, ParamAngleY: 20 }, raw.anchors);
      expect(deformSpy).toHaveBeenCalledTimes(1);
      expect(hasGridFoldInRegion(facePos, basePos, fCols, fRows, 372, 492, 325, 468)).toBe(false);

      // 3. deferredMouthParts: marking an unrelated part dirty when !frameChanged skips ALL mouth parts!
      deformSpy.mockClear();
      const bangs = raw.partMap.get('hair_bangs');
      bangs.needsDeform = true;
      renderer.render({ ...vowelO, ParamAngleX: 30, ParamAngleY: 20 }, RENDER_OPTS);
      const deformedIds = deformSpy.mock.calls.map(
        (call) => (call[0] as { meta: { id: string } }).meta.id
      );
      expect(deformedIds).toEqual(['hair_bangs']);

      // 4. Changing clip mask opacity invalidates and falls back from mouth_pout to mouth_cavity
      const cavity = raw.partMap.get('mouth_cavity');
      const pout = raw.partMap.get('mouth_pout');
      expect(pout.liveOpacity).toBeGreaterThan(0.99);
      expect(cavity.liveOpacity).toBeLessThan(0.01);

      renderer.updatePartState({ face_base: { visible: true, opacity: 0 } });
      renderer.render({ ...vowelO, ParamAngleX: 30, ParamAngleY: 20 }, RENDER_OPTS);
      expect(cavity.liveOpacity).toBeGreaterThan(0.99);
      expect(pout.liveOpacity).toBe(0);
    } finally {
      renderer.dispose();
    }
  });

  it('keeps rest pose bit-identical when mouth is closed (open=0, pucker=0, funnel=0)', async () => {
    const { renderer } = createMockRenderer();
    try {
      const rest = createDefaultParams();
      const posedRest: ParamValues = { ...rest, ParamAngleX: 18, ParamAngleY: -9, ParamAngleZ: 8 };

      await renderer.loadRig(parseRigManifest(makeSyntheticRig(), PACK_ID));
      renderer.render(posedRest, RENDER_OPTS);
      const plainFace = renderer.getPartDeformedPositions('face_base')!.slice();
      const plainExtra = renderer.getPartDeformedPositions('face_chin_shadow')!.slice();
      const plainNeck = renderer.getPartDeformedPositions('neck_shadow')!.slice();
      const plainCavity = renderer.getPartDeformedPositions('mouth_cavity')!.slice();

      // Adding jawMesh with dropPx=0 (same grid) must produce bit-identical rest vertices
      await renderer.loadRig(
        parseRigManifest(
          makeSyntheticRig({ jawMesh: { dropPx: 0, pivotY: 325, width: 120, bottomY: 380 } }),
          PACK_ID
        )
      );
      renderer.render(posedRest, RENDER_OPTS);
      expect(Array.from(renderer.getPartDeformedPositions('face_base')!)).toEqual(
        Array.from(plainFace)
      );
      expect(Array.from(renderer.getPartDeformedPositions('face_chin_shadow')!)).toEqual(
        Array.from(plainExtra)
      );
      expect(Array.from(renderer.getPartDeformedPositions('neck_shadow')!)).toEqual(
        Array.from(plainNeck)
      );
      expect(Array.from(renderer.getPartDeformedPositions('mouth_cavity')!)).toEqual(
        Array.from(plainCavity)
      );
    } finally {
      renderer.dispose();
    }
  });
});
