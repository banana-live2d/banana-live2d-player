import { describe, expect, it } from 'vitest';
import {
  computeMouthScaleX,
  computePoutBlend,
  computeTailSpineSet,
  computeUnifiedSkirtBounds,
  CuteRigPlayer,
  Live2DPhysicsEngine,
  Live2DWebGLRenderer,
  loadRigFromUrl,
  parseRigManifest,
  resolveArmAnchor,
  resolveCanvasPixelCoords,
  resolveHeadFinAnchor,
  resolveRigAssetUrl,
  Role,
  selectTailSpine,
  TONGUE_OPENS_MOUTH,
  TongueFrame,
  type ParamValues,
  type PlayerRendererLike,
  type RenderOptions,
  type RigManifest,
} from '../src/index.ts';
import { analyzeAudioBuffer, AudioLipSyncAnalyzer, scaleTimeline } from '../src/lipsync.ts';
import {
  DEFAULT_MEDIAPIPE_MODEL_PATH,
  DEFAULT_MEDIAPIPE_WASM_PATH,
  DeviceGyroTracker,
  IPhoneVtsTracker,
  WebcamFaceTracker,
  createDefaultTrackingConfig,
  mergeTrackingConfig,
} from '../src/tracking.ts';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';

function createMinimalRig(): RigManifest {
  return parseRigManifest(
    {
      schema: 2,
      modelName: 'TestRig',
      version: '1.0.0',
      canvasWidth: 512,
      canvasHeight: 512,
      headPivot: [256, 220],
      neckPivot: [256, 280],
      eyeLCenter: [220, 200],
      eyeRCenter: [292, 200],
      mouthCenter: [256, 250],
      expressions: [
        {
          id: 'happy',
          name: 'Happy',
          nameZh: '开心',
          params: {
            ParamEyeLSmile: 0.9,
            ParamEyeRSmile: 0.9,
            ParamMouthForm: 0.8,
          },
        },
      ],
      parts: [
        {
          id: 'face_base',
          name: 'Face',
          nameZh: '脸',
          group: 'face',
          zIndex: 10,
          pivot: [256, 220],
          meshCols: 4,
          meshRows: 4,
          src: './parts/face_base.png',
          bounds: { x: 180, y: 140, w: 152, h: 152 },
          visible: true,
          opacity: 1,
        },
      ],
    },
    'test-rig' as never
  );
}

describe('banana-live2d-player exports', () => {
  it('exposes core, lipsync, and tracking public APIs', () => {
    expect(typeof CuteRigPlayer).toBe('function');
    expect(typeof Live2DWebGLRenderer).toBe('function');
    expect(typeof Live2DPhysicsEngine).toBe('function');
    expect(typeof loadRigFromUrl).toBe('function');
    expect(typeof parseRigManifest).toBe('function');
    expect(typeof AudioLipSyncAnalyzer).toBe('function');
    expect(typeof analyzeAudioBuffer).toBe('function');
    expect(typeof scaleTimeline).toBe('function');
    expect(typeof WebcamFaceTracker).toBe('function');
    expect(typeof DeviceGyroTracker).toBe('function');
    expect(typeof IPhoneVtsTracker).toBe('function');
  });

  it('resolves canvas pixel coords and custom MediaPipe paths', () => {
    expect(
      resolveCanvasPixelCoords(50, 25, { left: 0, top: 0, width: 100, height: 100 }, 200, 200)
    ).toEqual({ glX: 100, glY: 149 });

    const defaultTracker = new WebcamFaceTracker();
    expect(defaultTracker.wasmPath).toBe(DEFAULT_MEDIAPIPE_WASM_PATH);
    expect(defaultTracker.modelAssetPath).toBe(DEFAULT_MEDIAPIPE_MODEL_PATH);

    const customTracker = new WebcamFaceTracker({
      wasmPath: 'https://cdn.example.com/wasm',
      modelAssetPath: 'https://cdn.example.com/face.task',
    });
    expect(customTracker.wasmPath).toBe('https://cdn.example.com/wasm');
    expect(customTracker.modelAssetPath).toBe('https://cdn.example.com/face.task');
  });
});

describe('resolveRigAssetUrl', () => {
  it('resolves relative, deduplicated, and absolute URLs cleanly', () => {
    expect(resolveRigAssetUrl('./model/parts/a.png', './model/rig.json')).toBe(
      './model/parts/a.png'
    );
    expect(resolveRigAssetUrl('./parts/a.png', 'https://cdn.example.com/rigs/elf/rig.json')).toBe(
      'https://cdn.example.com/rigs/elf/parts/a.png'
    );
    expect(
      resolveRigAssetUrl('./model/parts/a.png', 'https://cdn.example.com/model/rig.json')
    ).toBe('https://cdn.example.com/model/parts/a.png');
    expect(resolveRigAssetUrl('https://other.cdn/a.png', './model/rig.json')).toBe(
      'https://other.cdn/a.png'
    );
    expect(resolveRigAssetUrl('data:image/png;base64,xx', './model/rig.json')).toBe(
      'data:image/png;base64,xx'
    );
  });
});

describe('CuteRigPlayer (headless)', () => {
  it('drives expressions, cursor follow, overrides, view clamping, part states, and destroy', async () => {
    const manifest = createMinimalRig();
    const renders: Array<{ params: ParamValues; options: RenderOptions }> = [];
    const partUpdates: Array<Record<string, { visible: boolean; opacity: number }>> = [];
    let disposed = 0;

    const mockRenderer: PlayerRendererLike = {
      async loadRig() {},
      updatePartState(patch) {
        partUpdates.push(patch);
      },
      render(params, options) {
        renders.push({ params: { ...params }, options: { ...options } });
      },
      dispose() {
        disposed++;
      },
    };

    const player = new CuteRigPlayer(null, {
      renderer: mockRenderer,
      autoBlink: false,
      autoBreath: false,
      cursorFollow: false,
    });

    await player.loadManifest(manifest);
    expect(player.getManifest()).toBe(manifest);
    expect(player.setExpression('happy')).toBe(true);
    expect(player.setExpression('missing')).toBe(false);

    for (let i = 0; i < 10; i++) player.step(0.05, i * 0.05);
    expect(player.getParams().ParamMouthForm).toBeGreaterThan(0.7);

    player.setParam('ParamAngleX', 15);
    player.setParam('ParamAngleX', Number.NaN);
    expect(player.step(0.016, 1.0).ParamAngleX).toBe(15);
    player.clearParamOverrides();

    player.setCursor(10, -10);
    for (let i = 0; i < 10; i++) player.step(0.05, 2 + i * 0.05);
    expect(player.getParams().ParamAngleX).toBeGreaterThan(15);

    player.setView({ zoom: 99, panX: -99, panY: Number.NaN });
    player.step(0.016, 3.0);
    const last = renders[renders.length - 1];
    expect(last.options.zoom).toBe(4.0);
    expect(last.options.panX).toBe(-2);

    player.setPartState('face_base', { visible: false, opacity: 0.4 });
    expect(partUpdates[partUpdates.length - 1]).toEqual({
      face_base: { visible: false, opacity: 0.4 },
    });

    player.destroy();
    player.destroy();
    expect(disposed).toBe(1);
  });
});

describe('core physics & mouth helpers', () => {
  it('guards single-topology O/U mouth width, closed blep, and rig anchors', () => {
    expect(computePoutBlend(1.0, 1.0, false)).toBe(0);
    expect(computeMouthScaleX(-0.5, 1.0, 1.0, -0.1, false)).toBe(0.44);

    const blep = new TongueFrame().set(0.5, true);
    expect(blep.mouthOpenFloor).toBe(0);
    expect(blep.outLayerAlpha(1, 0, true)).toBeGreaterThan(0.9);
    expect(new TongueFrame().set(1.0).mouthOpenFloor).toBe(TONGUE_OPENS_MOUTH);

    const skirt = computeUnifiedSkirtBounds(
      [
        {
          role: Role.SKIRT_PLEATED,
          sideSign: 0,
          rootX: 250,
          rootY: 400,
          meta: { id: 'skirt', visible: true, bounds: { x: 200, y: 400, w: 100, h: 150 } },
        },
        {
          role: Role.CLOTH_SWAY,
          sideSign: 0,
          rootX: 250,
          rootY: 410,
          meta: { id: 'wide', visible: true, bounds: { x: 120, y: 410, w: 260, h: 160 } },
        },
      ],
      new Map()
    );
    expect(skirt).toEqual({
      hasSkirtBounds: true,
      skirtX: 120,
      skirtY: 400,
      skirtW: 260,
      skirtH: 150,
    });

    const finBase = {
      role: Role.HEAD_FIN,
      sideSign: 1,
      rootX: 100,
      rootY: 120,
      meta: { id: 'fin_L_base', visible: true, bounds: { x: 80, y: 100, w: 40, h: 60 } },
    };
    expect(resolveHeadFinAnchor([finBase], new Map([[finBase.meta.id, finBase]]), 'L')).toBe(
      finBase
    );

    const armBase = {
      role: Role.ARM_LIMB,
      sideSign: 1,
      rootX: 300,
      rootY: 260,
      meta: { id: 'arm_L_upper', visible: true, bounds: { x: 280, y: 260, w: 40, h: 100 } },
    };
    expect(resolveArmAnchor([armBase], new Map([[armBase.meta.id, armBase]]), 'L')).toBe(armBase);

    const spines = computeTailSpineSet(
      [
        {
          role: Role.WHALE_TAIL,
          sideSign: 1,
          rootX: 200,
          rootY: 500,
          meta: { id: 'tail_L', visible: true, bounds: { x: 80, y: 500, w: 120, h: 120 } },
        },
        {
          role: Role.WHALE_TAIL,
          sideSign: -1,
          rootX: 312,
          rootY: 500,
          meta: { id: 'tail_R', visible: true, bounds: { x: 312, y: 500, w: 120, h: 120 } },
        },
      ],
      new Map(),
      512,
      800
    );
    expect(selectTailSpine(spines, 1).dirX).toBeLessThan(0);
    expect(selectTailSpine(spines, -1).dirX).toBeGreaterThan(0);
  });

  it('rejects unreadable rigs and exposes tracking config helpers, and CuteRigPlayer externalForce', async () => {
    const raw = createSyntheticRigRaw();
    const packId = 'test' as Parameters<typeof parseRigManifest>[1];
    expect(() => parseRigManifest(raw, packId)).not.toThrow();
    raw.armSwing = { out: 3 };
    expect(() => parseRigManifest(raw, packId)).toThrow(/armSwing/);

    const baseCfg = createDefaultTrackingConfig({ smoothing: 0.5 });
    expect(baseCfg.smoothing).toBe(0.5);
    expect(baseCfg.privacyMode).toBe(true);
    const mergedCfg = mergeTrackingConfig(baseCfg, { headSensitivity: 1.5, privacyMode: false });
    expect(mergedCfg.headSensitivity).toBe(1.5);
    expect(mergedCfg.privacyMode).toBe(false);

    let lastRenderedParams: ParamValues | null = null;
    const player = new CuteRigPlayer(null, {
      autoBlink: false,
      autoBreath: false,
      cursorFollow: false,
      renderer: {
        loadRig: async () => {},
        updatePartState: () => {},
        render: (params) => {
          lastRenderedParams = { ...params };
        },
        dispose: () => {},
      },
    });
    await player.loadManifest(parseRigManifest(createSyntheticRigRaw(), 'synthetic' as never));
    player.setExternalForce({ gravityX: 0.9, gravityY: 0, impulseX: 1.2, impulseY: 0 });
    for (let i = 0; i < 12; i++) {
      player.step(1 / 60);
    }
    expect(lastRenderedParams).not.toBeNull();
    expect(Math.abs(lastRenderedParams!.ParamHairSide1)).toBeGreaterThan(0);
    player.setExternalForce(null);
    player.destroy();
  });
});
