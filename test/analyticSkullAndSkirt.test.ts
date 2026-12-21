import { describe, expect, it } from 'vitest';
import { parseRigManifest } from '../src/characters/parseRig.ts';
import { Live2DPhysicsEngine } from '../src/engine/physics.ts';
import { DEFAULT_PHYSICS_CHAINS } from '../src/engine/physicsChains.ts';
import { Role, type RigRole } from '../src/engine/rigRoles.ts';
import { SkullSurface } from '../src/engine/skullSurface.ts';
import { Live2DWebGLRenderer } from '../src/engine/webglRenderer.ts';
import { createDefaultPhysicsConfig, createDefaultRenderOptions } from '../src/sdk/player.ts';
import {
  createDefaultParams,
  PARAM_DEFINITIONS,
  type CharacterId,
  type CharacterRenderConfig,
  type ParamValues,
  type RenderOptions,
} from '../src/types/live2d.ts';

const PACK_ID = 'analytic-skull-and-skirt-test' as CharacterId;

const BASE_RENDER_CFG: CharacterRenderConfig = {
  bangsShadow: { alpha: 0.2, offsetY: 6 },
};

const DUMMY_IMAGE = {
  naturalWidth: 16,
  naturalHeight: 16,
  width: 16,
  height: 16,
} as unknown as HTMLImageElement;

function createMockWebGL2Canvas(): HTMLCanvasElement {
  const glStub = new Proxy(
    {
      drawingBufferWidth: 1024,
      drawingBufferHeight: 1536,
      getShaderParameter: () => true,
      getProgramParameter: () => true,
      getShaderInfoLog: () => '',
      getProgramInfoLog: () => '',
      createShader: () => ({}),
      createProgram: () => ({}),
      createTexture: () => ({}),
      createBuffer: () => ({}),
      createVertexArray: () => ({}),
      createFramebuffer: () => ({}),
      getUniformLocation: () => ({}),
      getAttribLocation: () => 0,
      getExtension: () => null,
      getParameter: () => 4096,
    } as Record<string, unknown>,
    {
      get(target, prop) {
        if (prop in target) return target[prop as string];
        if (typeof prop === 'string' && prop === prop.toUpperCase()) return 1;
        return () => undefined;
      },
    }
  );
  return {
    width: 1024,
    height: 1536,
    clientWidth: 1024,
    clientHeight: 1536,
    ownerDocument: { defaultView: { devicePixelRatio: 1 } },
    getContext: (type: string) => (type === 'webgl2' ? glStub : null),
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    getBoundingClientRect: () => ({ width: 1024, height: 1536, left: 0, top: 0 }),
  } as unknown as HTMLCanvasElement;
}

function makeRenderer(): Live2DWebGLRenderer {
  return new Live2DWebGLRenderer(createMockWebGL2Canvas(), {
    loadImage: async () => DUMMY_IMAGE,
  });
}

function renderOpts(timeSec = 0): RenderOptions {
  return { ...createDefaultRenderOptions(), timeSec };
}

function makeRawPart(id: string, zIndex: number, extra: Record<string, unknown> = {}) {
  return {
    id,
    name: id,
    group: 'body',
    zIndex,
    pivot: [512, 620],
    meshCols: 4,
    meshRows: 4,
    src: `./parts/${id}.png`,
    bounds: { x: 400, y: 560, w: 224, h: 280 },
    visible: true,
    opacity: 1,
    ...extra,
  };
}

function makeRawRig(
  extra: Record<string, unknown> = {},
  extraParts: Record<string, unknown>[] = []
) {
  return {
    schema: 2,
    modelName: 'AnalyticSkullSkirtRig',
    version: '1.0.0',
    canvasWidth: 1024,
    canvasHeight: 1536,
    headPivot: [512, 360],
    neckPivot: [512, 460],
    eyeLCenter: [560, 290],
    eyeRCenter: [464, 290],
    mouthCenter: [512, 355],
    bust: false,
    parts: [
      makeRawPart('hair_back', 5, {
        group: 'hair',
        role: 'back_hair_warp',
        pivot: [512, 260],
        bounds: { x: 280, y: 120, w: 464, h: 980 },
        meshCols: 6,
        meshRows: 12,
      }),
      makeRawPart('body_inner', 10, {
        group: 'body',
        role: 'body_inner',
        pivot: [512, 660],
        bounds: { x: 380, y: 460, w: 264, h: 420 },
      }),
      makeRawPart('skirt_pleated', 15, {
        group: 'body',
        role: 'skirt_pleated',
        pivot: [512, 820],
        bounds: { x: 352, y: 820, w: 320, h: 200 },
        meshCols: 8,
        meshRows: 6,
      }),
      makeRawPart('overskirt_front', 16, {
        group: 'body',
        role: 'cloth_sway',
        pivot: [512, 820],
        bounds: { x: 300, y: 820, w: 424, h: 400 },
        meshCols: 8,
        meshRows: 8,
      }),
      makeRawPart('face_base', 20, {
        group: 'face',
        role: 'face_base',
        pivot: [512, 360],
        bounds: { x: 400, y: 200, w: 224, h: 220 },
      }),
      makeRawPart('hair_side_L', 30, {
        group: 'hair',
        role: 'hair_side',
        side: 'L',
        pivot: [580, 250],
        bounds: { x: 540, y: 200, w: 110, h: 520 },
        meshCols: 4,
        meshRows: 10,
      }),
      makeRawPart('hair_bangs', 35, {
        group: 'hair',
        role: 'hair_bangs',
        pivot: [512, 210],
        bounds: { x: 390, y: 150, w: 244, h: 170 },
        meshCols: 6,
        meshRows: 6,
      }),
      makeRawPart('headdress', 40, {
        group: 'accessory',
        role: 'maid_headdress',
        pivot: [512, 160],
        bounds: { x: 370, y: 120, w: 284, h: 90 },
      }),
      ...extraParts,
    ],
    ...extra,
  };
}

describe('Part A: Unified analytic SkullSurface (faceTurn.hairModel)', () => {
  it('[D2] validates faceTurn.hairModel and keeps contentHash bit-identical when omitted', () => {
    const omitted = parseRigManifest(makeRawRig({ faceTurn: { chinHeight: 1.0 } }), PACK_ID);
    expect(omitted.faceTurn?.hairModel).toBeUndefined();
    expect(Object.hasOwn(omitted.faceTurn!, 'hairModel')).toBe(false);

    const keyform = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'keyform' } }),
      PACK_ID
    );
    expect(keyform.faceTurn?.hairModel).toBe('keyform');

    const analytic = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'analytic' } }),
      PACK_ID
    );
    expect(analytic.faceTurn?.hairModel).toBe('analytic');
    expect(analytic.contentHash).not.toBe(omitted.contentHash);

    expect(() =>
      parseRigManifest(makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'dome' } }), PACK_ID)
    ).toThrow(/hairModel/i);
    expect(() =>
      parseRigManifest(makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 42 } }), PACK_ID)
    ).toThrow(/hairModel/i);
  });

  it('keeps horizontal Jacobian 1 + d(du)/du > 0.15 across U in [-2.4, 2.4], V in [-2.4, 12.0] for all hair/headwear roles', () => {
    const manifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'analytic' } }),
      PACK_ID
    );
    const skull = new SkullSurface();
    const span = 96;
    const cx = 512;
    const cy = 290;
    const epsU = 1e-3;
    const roles: RigRole[] = [
      Role.BACK_HAIR_WARP,
      Role.HAIR_BACK_STRAND,
      Role.HAIR_SIDE,
      Role.HAIR_BANGS,
      Role.TWINTAIL,
      Role.MAID_HEADDRESS,
      Role.PROP_HEAD,
      Role.AHOGE,
      Role.BUTTERFLY,
    ];

    for (const yaw of [-1, -0.5, 0.5, 1]) {
      for (const pitch of [-1, 0, 1]) {
        skull.prepare(manifest, span, yaw, pitch);
        skull.setNeckShift(0.035 * span * yaw, 0);
        for (const role of roles) {
          let minJ = Infinity;
          for (let v = -2.4; v <= 12.0 + 1e-6; v += 0.4) {
            for (let u = -2.4; u <= 2.4 + 1e-6; u += 0.2) {
              const xPlus = cx + (u + epsU) * span;
              const xMinus = cx + (u - epsU) * span;
              const y = cy + v * span;
              skull.project(xPlus, y, role, false);
              const duPlus = (skull.x - xPlus) / span;
              skull.project(xMinus, y, role, false);
              const duMinus = (skull.x - xMinus) / span;
              const J = 1 + (duPlus - duMinus) / (2 * epsU);
              if (J < minJ) minJ = J;
            }
          }
          expect(
            minJ,
            `role=${role} yaw=${yaw} pitch=${pitch} had min horizontal Jacobian ${minJ}`
          ).toBeGreaterThan(0.15);
        }
      }
    }
  });

  it('[D4] blends crown solidOffset into RearHair C1-smoothly across v in [-0.2, 0.5] with zero carryYaw jump', () => {
    const manifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'analytic' } }),
      PACK_ID
    );
    const skull = new SkullSurface();
    const span = 96;
    const cx = 512;
    const cy = 290;

    for (const role of [Role.BACK_HAIR_WARP, Role.HAIR_BACK_STRAND, Role.TWINTAIL] as const) {
      for (const pitch of [-1, 0, 1]) {
        skull.prepare(manifest, span, 1, pitch);
        skull.setNeckShift(0.035 * span, 0);

        const dvStep = 0.02;
        for (const u of [-1.2, 0, 1.2]) {
          const samples: Array<{ du: number; dv: number }> = [];
          for (let v = -0.2; v <= 0.5 + 1e-9; v += dvStep) {
            const x = cx + u * span;
            const y = cy + v * span;
            skull.project(x, y, role, false);
            samples.push({ du: (skull.x - x) / span, dv: (skull.y - y) / span });
          }

          // Check no step jump (Lipschitz) and smooth C^1 first derivative across the band
          let maxFirstDiffU = 0;
          let maxSecondDiffU = 0;
          let maxSecondDiffV = 0;
          for (let i = 1; i < samples.length; i++) {
            const dU = Math.abs(samples[i].du - samples[i - 1].du);
            if (dU > maxFirstDiffU) maxFirstDiffU = dU;
          }
          for (let i = 1; i < samples.length - 1; i++) {
            const d2U = Math.abs(samples[i + 1].du - 2 * samples[i].du + samples[i - 1].du);
            const d2V = Math.abs(samples[i + 1].dv - 2 * samples[i].dv + samples[i - 1].dv);
            if (d2U > maxSecondDiffU) maxSecondDiffU = d2U;
            if (d2V > maxSecondDiffV) maxSecondDiffV = d2V;
          }
          // A jump discontinuity of 0.11 (carryYaw) would produce maxFirstDiffU >= 0.11 and maxSecondDiffU >= 0.11
          expect(maxFirstDiffU, `${role} u=${u} pitch=${pitch}`).toBeLessThan(0.06);
          expect(maxSecondDiffU, `${role} u=${u} pitch=${pitch}`).toBeLessThan(0.015);
          expect(maxSecondDiffV, `${role} u=${u} pitch=${pitch}`).toBeLessThan(0.015);
        }
      }
    }
  });

  it('reuses a single preallocated HeadSolid and RearHair across frames (zero per-frame allocation)', () => {
    const manifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'analytic' } }),
      PACK_ID
    );
    const skull = new SkullSurface();
    skull.prepare(manifest, 96, 0.5, 0.2);
    const solid1 = skull.solid;
    const rear1 = skull.rear;
    expect(solid1).not.toBeNull();
    expect(rear1.active).toBe(true);

    skull.prepare(manifest, 96, -0.8, -0.4);
    expect(skull.solid).toBe(solid1);
    expect(skull.rear).toBe(rear1);
    expect(skull.rear.active).toBe(true);

    // Deactivating via span = 0 clears synthesized analytic state cleanly for standalone callers
    skull.prepare(manifest, 0, 0, 0);
    expect(skull.analytic).toBe(false);
    expect(skull.solid).toBeNull();
    expect(skull.rear.active).toBe(false);
  });

  it('routes anchored head roles uniformly and projects BUTTERFLY behind the skull in analytic mode', () => {
    const manifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'analytic' } }),
      PACK_ID
    );
    const skull = new SkullSurface();
    const span = 96;
    skull.prepare(manifest, span, 1, 0.3);
    skull.setNeckShift(0.035 * span, 0);

    // Anchored CAT_EAR / PROP_HEAD translates all vertices identically
    skull.anchorAt(560, 200, 0.35, true);
    skull.project(520, 140, Role.CAT_EAR, false);
    const dx1 = skull.x - 520;
    const dy1 = skull.y - 140;
    skull.project(610, 220, Role.CAT_EAR, false);
    const dx2 = skull.x - 610;
    const dy2 = skull.y - 220;
    expect(dx1).toBeCloseTo(dx2, 8);
    expect(dy1).toBeCloseTo(dy2, 8);
    skull.clearAnchor();

    // Unanchored BUTTERFLY at rear center moves opposite yaw
    for (const yaw of [-1, 1]) {
      skull.prepare(manifest, span, yaw, 0);
      skull.setNeckShift(0.035 * span * yaw, 0);
      skull.project(512, 260, Role.BUTTERFLY, false);
      expect((skull.x - 512) * yaw).toBeLessThan(0);
    }
  });

  it('attenuates long hair smoothly below vJaw and preserves 100% bit-identity when hairModel is omitted vs keyform', async () => {
    const omittedManifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0 } }),
      PACK_ID
    );
    const keyformManifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'keyform' } }),
      PACK_ID
    );
    const analyticManifest = parseRigManifest(
      makeRawRig({ faceTurn: { chinHeight: 1.0, hairModel: 'analytic' } }),
      PACK_ID
    );

    const turned: ParamValues = {
      ...createDefaultParams(),
      ParamAngleX: 25,
      ParamAngleY: -12,
      ParamAngleZ: 8,
    };

    const rOmitted = makeRenderer();
    await rOmitted.loadRig(omittedManifest, BASE_RENDER_CFG);
    rOmitted.render(turned, renderOpts(0));

    const rKeyform = makeRenderer();
    await rKeyform.loadRig(keyformManifest, BASE_RENDER_CFG);
    rKeyform.render(turned, renderOpts(0));

    const rAnalytic = makeRenderer();
    await rAnalytic.loadRig(analyticManifest, BASE_RENDER_CFG);
    rAnalytic.render(turned, renderOpts(0));

    for (const id of ['hair_back', 'hair_side_L', 'hair_bangs', 'headdress', 'face_base']) {
      const pOmit = rOmitted.getPartDeformedPositions(id)!;
      const pKey = rKeyform.getPartDeformedPositions(id)!;
      const pAna = rAnalytic.getPartDeformedPositions(id)!;
      expect(pOmit).toEqual(pKey);
      for (let i = 0; i < pAna.length; i++) {
        expect(Number.isFinite(pAna[i])).toBe(true);
      }
    }

    // Analytic hair_back must actually differ from legacy keyform on a long-hair turn
    const backKey = rKeyform.getPartDeformedPositions('hair_back')!;
    const backAna = rAnalytic.getPartDeformedPositions('hair_back')!;
    let maxDiff = 0;
    for (let i = 0; i < backKey.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(backKey[i] - backAna[i]));
    }
    expect(maxDiff).toBeGreaterThan(2);
  });
});

describe('Part B: 2-stage skirt S-wave (ParamSkirtSway2) & sway-only C1 sv > 1 continuation', () => {
  it('defines ParamSkirtSway2 in PARAM_DEFINITIONS and upgrades default skirt chain without shifting node 0', () => {
    const def = PARAM_DEFINITIONS.find((d) => d.id === 'ParamSkirtSway2');
    expect(def).toBeDefined();
    expect(def?.min).toBe(-1.5);
    expect(def?.max).toBe(1.5);
    expect(def?.defaultValue).toBe(0);
    expect(def?.readOnlyPhysics).toBe(true);
    expect(createDefaultParams().ParamSkirtSway2).toBe(0);

    const skirtSpec = DEFAULT_PHYSICS_CHAINS.find((c) => c.id === 'skirt');
    expect(skirtSpec).toBeDefined();
    expect(skirtSpec?.nodes.length).toBe(2);
    expect(skirtSpec?.outputs).toEqual([
      { param: 'ParamSkirtSway', node: 0 },
      { param: 'ParamSkirtSway2', node: 1 },
    ]);

    // Compare node 0 ParamSkirtSway against a 1-node skirt chain: must be bit-identical!
    const oneNodeChains = DEFAULT_PHYSICS_CHAINS.map((c) =>
      c.id === 'skirt'
        ? { ...c, nodes: [c.nodes[0]], outputs: [{ param: 'ParamSkirtSway', node: 0 }] }
        : c
    );
    const engTwo = new Live2DPhysicsEngine();
    const engOne = new Live2DPhysicsEngine();
    engOne.setChains(oneNodeChains);

    const cfg = {
      ...createDefaultPhysicsConfig(),
      breathEnabled: false,
      autoBlink: false,
      ledPulse: false,
    };
    let sawOppositeSignLag = false;
    for (let i = 0; i < 240; i++) {
      // Sharp body sway reversal to excite S-wave turnaround lag
      const bodyX = i < 30 ? 15 * (i / 30) : i < 60 ? 15 - 30 * ((i - 30) / 30) : 0;
      const input: ParamValues = { ...createDefaultParams(), ParamBodyAngleX: bodyX };
      const outTwo = engTwo.update(1 / 60, input, cfg, false);
      const outOne = engOne.update(1 / 60, input, cfg, false);

      expect(outTwo.ParamSkirtSway).toBe(outOne.ParamSkirtSway);
      if (
        (outTwo.ParamSkirtSway > 0.02 && outTwo.ParamSkirtSway2 < -0.02) ||
        (outTwo.ParamSkirtSway < -0.02 && outTwo.ParamSkirtSway2 > 0.02)
      ) {
        sawOppositeSignLag = true;
      }
      expect(Number.isFinite(outTwo.ParamSkirtSway2)).toBe(true);
      expect(Math.abs(outTwo.ParamSkirtSway2)).toBeLessThanOrEqual(1.5);
    }
    expect(sawOppositeSignLag).toBe(true);
  });

  it('[D14.5] falls back cleanly to s2 = s1 when custom manifest.physics omits ParamSkirtSway2', async () => {
    const customOneNodeSkirt = DEFAULT_PHYSICS_CHAINS.map((c) =>
      c.id === 'skirt'
        ? { ...c, nodes: [c.nodes[0]], outputs: [{ param: 'ParamSkirtSway', node: 0 }] }
        : c
    );
    const customManifest = parseRigManifest(
      makeRawRig({ physics: { chains: customOneNodeSkirt } }),
      PACK_ID
    );
    const defaultManifest = parseRigManifest(makeRawRig(), PACK_ID);

    const rCustom = makeRenderer();
    await rCustom.loadRig(customManifest, BASE_RENDER_CFG);
    // ParamSkirtSway2 is 0 (default) as it would be when custom chains never write it
    rCustom.render(
      { ...createDefaultParams(), ParamSkirtSway: 0.7, ParamSkirtSway2: 0 },
      renderOpts(0)
    );

    const rDefaultMatched = makeRenderer();
    await rDefaultMatched.loadRig(defaultManifest, BASE_RENDER_CFG);
    // Default rig with explicit s2 === s1 must match custom rig bit-identically
    rDefaultMatched.render(
      { ...createDefaultParams(), ParamSkirtSway: 0.7, ParamSkirtSway2: 0.7 },
      renderOpts(0)
    );

    const rDefaultLagged = makeRenderer();
    await rDefaultLagged.loadRig(defaultManifest, BASE_RENDER_CFG);
    rDefaultLagged.render(
      { ...createDefaultParams(), ParamSkirtSway: 0.7, ParamSkirtSway2: -0.3 },
      renderOpts(0)
    );

    // Pre-0.13.0 caller omitting ParamSkirtSway2 must fall back cleanly to s2 = s1 (zero NaN!)
    const legacyParams = { ...createDefaultParams(), ParamSkirtSway: 0.7 } as Record<
      string,
      number
    >;
    delete legacyParams.ParamSkirtSway2;
    const rLegacyParams = makeRenderer();
    await rLegacyParams.loadRig(defaultManifest, BASE_RENDER_CFG);
    rLegacyParams.render(legacyParams as unknown as ParamValues, renderOpts(0));
    const legacyPleated = rLegacyParams.getPartDeformedPositions('skirt_pleated')!;
    const legacyOver = rLegacyParams.getPartDeformedPositions('overskirt_front')!;
    for (let i = 0; i < legacyPleated.length; i++) {
      expect(Number.isFinite(legacyPleated[i])).toBe(true);
    }
    for (let i = 0; i < legacyOver.length; i++) {
      expect(Number.isFinite(legacyOver[i])).toBe(true);
    }
    expect(legacyPleated).toEqual(rDefaultMatched.getPartDeformedPositions('skirt_pleated'));
    expect(legacyOver).toEqual(rDefaultMatched.getPartDeformedPositions('overskirt_front'));

    expect(rCustom.getPartDeformedPositions('skirt_pleated')).toEqual(
      rDefaultMatched.getPartDeformedPositions('skirt_pleated')
    );
    expect(rCustom.getPartDeformedPositions('overskirt_front')).toEqual(
      rDefaultMatched.getPartDeformedPositions('overskirt_front')
    );

    // Lagged s2 = -0.3 must produce a meaningfully different S-wave profile from s2 = +0.7
    const matchedPos = rDefaultMatched.getPartDeformedPositions('skirt_pleated')!;
    const laggedPos = rDefaultLagged.getPartDeformedPositions('skirt_pleated')!;
    let maxLagDiff = 0;
    for (let i = 0; i < matchedPos.length; i++) {
      maxLagDiff = Math.max(maxLagDiff, Math.abs(matchedPos[i] - laggedPos[i]));
    }
    expect(maxLagDiff).toBeGreaterThan(10);
  });

  it('[D13] preserves exact 0.000 px neutral-rest delta on sv > 1 vertices at ParamBreath = 0.5 and zero timeSec drift', async () => {
    const manifest = parseRigManifest(makeRawRig(), PACK_ID);
    const renderer = makeRenderer();
    await renderer.loadRig(manifest, BASE_RENDER_CFG);

    const rest = createDefaultParams();
    expect(rest.ParamBreath).toBe(0.5);
    renderer.render(rest, renderOpts(0));
    const posT0 = new Float32Array(renderer.getPartDeformedPositions('overskirt_front')!);
    const base = renderer.getPartBasePositions('overskirt_front')!;

    // Verify zero timeSec drift
    renderer.render(rest, renderOpts(12.5));
    const posT12 = renderer.getPartDeformedPositions('overskirt_front')!;
    expect(posT12).toEqual(posT0);

    // skirt_pleated spans y in [820, 1020] (skirtH = 200).
    // overskirt_front spans y in [820, 1220] with meshRows = 8 -> row 4 is y = 1020 (sv = 1.0),
    // rows 5..8 have y = 1070..1220 (sv = 1.25..2.0).
    // At rest (s1 = s2 = 0, ParamBreath = 0.5), flare = 2.0 from breath; the sway-only sv > 1
    // continuation MUST add exact 0.000 px so every row 5..8 vertex has identical dx to row 4
    // (sv = 1.0) in the same column, and exact 0.000 px dy beyond the body breath baseline!
    const cols = 8 + 1;
    const raw = renderer as unknown as {
      evalBodyPointInPlace: (x: number, y: number, depth: number, includeBreath: boolean) => void;
      tmpX: number;
      tmpY: number;
    };
    for (let c = 0; c < cols; c++) {
      const hemIdx = (4 * cols + c) * 2;
      const hemDx = posT0[hemIdx] - base[hemIdx];
      for (let r = 5; r <= 8; r++) {
        const idx = (r * cols + c) * 2;
        const dx = posT0[idx] - base[idx];
        // Horizontal rest displacement matches sv = 1.0 hem to the exact bit (0.000 px flare extrapolation!)
        expect(dx - hemDx, `row=${r} col=${c} dx rest extension`).toBe(0);
        // Vertical rest position matches pure body point at (baseX + hemDx, baseY) with 0.000 px skirt dy
        raw.evalBodyPointInPlace(base[idx] + hemDx, base[idx + 1], 1.05, true);
        expect(posT0[idx + 1] - Math.fround(raw.tmpY), `row=${r} col=${c} dy rest extension`).toBe(
          0
        );
      }
    }
  });

  it('continues smoothly across sv = 1 with bounded extension and produces non-linear pleat variation across su', async () => {
    const manifest = parseRigManifest(makeRawRig(), PACK_ID);
    const renderer = makeRenderer();
    await renderer.loadRig(manifest, BASE_RENDER_CFG);

    // 1. Active sway with S-wave lag (s1 = 0.8, s2 = -0.25) -> non-linear pleat ripples across su
    renderer.render(
      { ...createDefaultParams(), ParamSkirtSway: 0.8, ParamSkirtSway2: -0.25 },
      renderOpts(0)
    );
    const pleatedPos = renderer.getPartDeformedPositions('skirt_pleated')!;
    const pleatedBase = renderer.getPartBasePositions('skirt_pleated')!;
    const pCols = 8 + 1;
    const hemRow = 6;
    const hemDx: number[] = [];
    for (let c = 0; c < pCols; c++) {
      const idx = (hemRow * pCols + c) * 2;
      hemDx.push(pleatedPos[idx] - pleatedBase[idx]);
    }
    // Check non-linear pleat variation across su (deviation from straight line between endpoints;
    // the old affine grid had ~0.00003 px float32 rounding only, while pleat_c produces an S-ripple).
    let maxNonLinearity = 0;
    for (let c = 1; c < pCols - 1; c++) {
      const t = c / (pCols - 1);
      const linear = hemDx[0] + (hemDx[pCols - 1] - hemDx[0]) * t;
      maxNonLinearity = Math.max(maxNonLinearity, Math.abs(hemDx[c] - linear));
    }
    expect(maxNonLinearity).toBeGreaterThan(0.4);

    // 2. Active sway (s1 = 0.6, s2 = 0.85) -> leeward billow + smooth continuation across sv = 1
    renderer.render(
      { ...createDefaultParams(), ParamSkirtSway: 0.6, ParamSkirtSway2: 0.85 },
      renderOpts(0)
    );
    const swayPleatedPos = renderer.getPartDeformedPositions('skirt_pleated')!;
    const rightSpan =
      swayPleatedPos[(hemRow * pCols + (pCols - 1)) * 2] -
      pleatedBase[(hemRow * pCols + (pCols - 1)) * 2] -
      (swayPleatedPos[(hemRow * pCols + 4) * 2] - pleatedBase[(hemRow * pCols + 4) * 2]);
    const leftSpan =
      swayPleatedPos[(hemRow * pCols + 4) * 2] -
      pleatedBase[(hemRow * pCols + 4) * 2] -
      (swayPleatedPos[(hemRow * pCols + 0) * 2] - pleatedBase[(hemRow * pCols + 0) * 2]);
    // Leeward side (+su when s2 > 0) flares wider than windward side (-su)
    expect(rightSpan).toBeGreaterThan(leftSpan + 0.5);

    const overPos = renderer.getPartDeformedPositions('overskirt_front')!;
    const overBase = renderer.getPartBasePositions('overskirt_front')!;
    const oCols = 8 + 1;
    const midCol = 4; // center su = 0.5
    const dxAt = (r: number) => {
      const idx = (r * oCols + midCol) * 2;
      return overPos[idx] - overBase[idx];
    };
    const dyAt = (r: number) => {
      const idx = (r * oCols + midCol) * 2;
      return overPos[idx + 1] - overBase[idx + 1];
    };
    // Row 3 (sv=0.75) -> Row 4 (sv=1.0) -> Row 5 (sv=1.25) -> Row 8 (sv=2.0)
    const dBefore = dxAt(4) - dxAt(3);
    const dAfter1 = dxAt(5) - dxAt(4);
    const dAfter4 = dxAt(8) - dxAt(7);
    expect(dBefore).toBeGreaterThan(0);
    expect(dAfter1).toBeGreaterThan(0); // non-zero continuation below sv = 1 (not clamped!)
    expect(dAfter4).toBeGreaterThan(0);
    expect(dAfter4).toBeLessThan(dAfter1); // concave / bounded growth via o / (1 + 0.45*o)
    expect(dyAt(5)).toBeLessThan(dyAt(4)); // arc-lift continues smoothly below hem

    // 3. 60 Hz vs 144 Hz frame-rate invariance and 30 Hz stability for ParamSkirtSway2
    const runRate = (hz: number) => {
      const eng = new Live2DPhysicsEngine();
      const cfg = {
        ...createDefaultPhysicsConfig(),
        breathEnabled: false,
        autoBlink: false,
        ledPulse: false,
      };
      const samples: number[] = [];
      let t = 0;
      let next = 1 / 30;
      while (samples.length < 90) {
        const dt = Math.min(1 / hz, next - t + 1e-12);
        t += dt;
        const out = eng.update(
          dt,
          {
            ...createDefaultParams(),
            ParamBodyAngleX: 12 * Math.sin(t * 2.1),
            ParamBodyAngleZ: 8 * Math.sin(t * 1.5),
          },
          cfg,
          false
        );
        expect(Number.isFinite(out.ParamSkirtSway2)).toBe(true);
        expect(Math.abs(out.ParamSkirtSway2)).toBeLessThanOrEqual(1.5);
        if (t >= next - 1e-9) {
          samples.push(out.ParamSkirtSway2);
          next += 1 / 30;
        }
      }
      return samples;
    };
    const s60 = runRate(60);
    const s144 = runRate(144);
    const s30 = runRate(30);
    const maxSpread144 = Math.max(...s60.map((v, i) => Math.abs(v - s144[i])));
    const peak60 = Math.max(...s60.map(Math.abs));
    const peak30 = Math.max(...s30.map(Math.abs));
    expect(maxSpread144).toBeLessThan(0.015);
    expect(peak60).toBeGreaterThan(0.1);
    expect(Math.abs(peak30 - peak60) / peak60).toBeLessThan(0.05);
  });
});
