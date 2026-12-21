import { describe, expect, it } from 'vitest';
import {
  DEFAULT_PHYSICS_CHAINS,
  ModelMotionPlayer,
  PARAM_DEFINITIONS,
  Role,
  createDefaultParams,
  extraLabels,
  extraMirrorChannels,
  parseModelMotions,
  parseRigManifest,
  refineRender,
  rigLayout,
  type CharacterId,
  type CharacterRenderConfig,
  type Live2DPartMeta,
  type ParamId,
} from '../src/index.ts';
import { MIRROR_NEGATE } from '../src/engine/keyformMirror.ts';

function layer(id: string, options: Record<string, unknown> = {}) {
  return {
    id,
    name: id,
    nameZh: id,
    group: 'hair',
    zIndex: 1,
    bounds: { x: 10, y: 12, w: 80, h: 70 },
    src: './parts/' + id + '.png',
    pivot: [50, 18],
    meshCols: 4,
    meshRows: 5,
    ...options,
  };
}

const rig = (...parts: Record<string, unknown>[]) => ({
  format: 4,
  schema: 2,
  modelName: 'layers',
  canvasWidth: 100,
  canvasHeight: 130,
  headPivot: [50, 40],
  eyeLCenter: [38, 40],
  eyeRCenter: [62, 40],
  mouthCenter: [50, 54],
  bust: false,
  parts,
});

const motion = (id: string, params: unknown, fields: Record<string, unknown> = {}) => ({
  id,
  durationSec: 1,
  keyframes: [{ params }, { params }],
  ...fields,
});

describe('studio runtime upgrades in banana-live2d-player', () => {
  it('exposes extended physics parameter defaults, labels, and mirror channels', () => {
    const defaults = createDefaultParams();
    expect(Object.keys(defaults).length).toBe(PARAM_DEFINITIONS.length);
    expect(DEFAULT_PHYSICS_CHAINS.length).toBeGreaterThan(0);
    for (const id of extraMirrorChannels) {
      expect(defaults[id]).toBe(0);
      expect(MIRROR_NEGATE.has(id)).toBe(true);
    }
    expect(extraLabels('en').ParamHeadRibbon1).toBe('Head Ribbon Bend');
    expect(extraLabels('zh-CN').ParamHeadPendant).toBe('头饰垂坠');
  });

  it('round-trips back layers, inverse clipping, and glow through parseRigManifest', () => {
    const initial = rig(
      layer('cover', { maskOnly: true }),
      layer('rear', {
        globeLayer: 'behind',
        clipBy: 'cover',
        clipInvert: true,
        ledGlow: false,
        zIndex: 2,
      })
    );
    const before = structuredClone(initial);
    const shapeId = 'shape' as CharacterId;
    const read = () => parseRigManifest(initial, shapeId);
    const result = read();
    expect(initial).toEqual(before);
    expect(result.parts[0].maskOnly).toBe(true);
    expect(result.parts[1].globeLayer).toBe('behind');
    expect(result.parts[1].clipInvert).toBe(true);
    expect(result.parts[1].ledGlow).toBe(false);
    expect(result.capabilities.ledGlow).toBe(false);
    expect(result.contentHash).toBe(read().contentHash);

    for (const [index, key, value] of [
      [0, 'maskOnly', false],
      [1, 'clipInvert', false],
      [1, 'ledGlow', true],
      [1, 'globeLayer', 'base'],
    ] as const) {
      const changed = structuredClone(initial);
      (changed.parts[index] as Record<string, unknown>)[key] = value;
      const next = parseRigManifest(changed, shapeId);
      expect(next.contentHash).not.toBe(result.contentHash);
      if (key === 'ledGlow') expect(next.capabilities.ledGlow).toBe(true);
    }

    for (const option of [
      { clipInvert: true },
      { maskOnly: 'off' },
      { ledGlow: 0 },
      { globeLayer: 'other' },
    ]) {
      expect(() => parseRigManifest(rig(layer('a', option)), shapeId)).toThrow(
        new RegExp(Object.keys(option)[0])
      );
    }

    expect(() => parseRigManifest(initial, shapeId, { maxCanvasDim: 90 })).toThrow(/exceed/);
  });

  it('derives rigLayout conventions from authored data independently of visibility', () => {
    const panel = { role: Role.SKIRT_PLEATED, meta: {} as Live2DPartMeta };
    const emptyRender = {} as CharacterRenderConfig;
    expect(rigLayout([panel], emptyRender).worldSkirt).toBe(false);
    expect(rigLayout([panel, panel], emptyRender).worldSkirt).toBe(true);

    const legacy = rigLayout([panel], emptyRender);
    expect(legacy.projectLids).toBe(true);
    expect(legacy.cavityCutoff).toBe(0.32);

    const parts = [
      panel,
      { role: Role.CLOTH_SWAY, meta: { maskOnly: true, visible: false } as Live2DPartMeta },
    ];
    const layered = rigLayout(parts, emptyRender);
    expect(layered.projectLids).toBe(false);
    expect(layered.cavityCutoff).toBe(0.12);
    expect(layered.worldSkirt).toBe(true);

    parts[1].meta.visible = true;
    expect(rigLayout(parts, emptyRender)).toEqual(layered);

    const authored = rigLayout(parts, {
      headSolid: {},
      lipSeam: {},
    } as unknown as CharacterRenderConfig);
    expect(authored.projectLids).toBe(true);
    expect(authored.authoredMouth).toBe(true);
    expect(authored.cavityCutoff).toBe(0.32);
  });

  it('validates and preserves render extensions via refineRender', () => {
    const base = {
      bangsShadow: { alpha: 0.2, offsetY: 6 },
      mouthLine: true,
    } as unknown as CharacterRenderConfig;
    const render = {
      bangsShadow: { soft: 1.5, inset: { lock: 2 } },
      sampling: { anisotropy: 4, mipBias: -0.4, filterGroups: ['face', 'hair'] },
      headSolid: {
        at: [45, 42],
        radii: [24, 25, 22],
        turn: 22,
        up: 15,
        down: 18,
        neck: [45, 66, 1],
      },
      bodice: {
        neck: [50, 54],
        choker: [50, 62],
        buckle: [50, 72],
        plush: { part: 'doll', at: [25, 70] },
        wrist: [30, 77],
        lapel: 'top',
      },
      skirtDrape: {
        waist: [50, 80],
        hem: 105,
        feet: 125,
        halfWidth: 30,
        cord: 'chain',
        panels: [
          { at: [40, 84], part: 'a' },
          { at: [60, 84], part: 'b' },
        ],
      },
      cordBridge: { part: 'chain', from: [34, 88, 2, 3], to: [67, 88, 2, 3], ink: [0.1, 0.2, 0.3] },
    };
    const before = structuredClone(render);
    const parse = (changes?: Record<string, unknown>) =>
      refineRender(base, { ...render, ...changes }, 'pack');
    const result = parse();
    expect(render).toEqual(before);
    for (const k of ['sampling', 'headSolid', 'skirtDrape', 'cordBridge', 'bodice'] as const) {
      expect(result[k]).toEqual(render[k]);
    }
    expect(result.bangsShadow.alpha).toBe(0.2);
    expect(result.bangsShadow.inset?.lock).toBe(2);
    expect(result.mouthLine).toBe(true);

    for (const [k, v] of [
      ['headSolid', { radii: [0, 1, 2] }],
      ['sampling', { anisotropy: 0 }],
      ['skirtDrape', { feet: 93 }],
      ['bodice', { choker: [5, 7] }],
      ['cordBridge', { lift: 2 }],
    ] as const) {
      expect(() => parse({ [k]: { ...(render[k] as Record<string, unknown>), ...v } })).toThrow(
        new RegExp(k)
      );
    }
  });

  it('plays additive idle motions and click takeovers cleanly via ModelMotionPlayer', () => {
    const [idle, click] = parseModelMotions({
      motions: [
        motion('breathe', { ParamAngleX: 3 }, { loop: true }),
        motion('look', { ParamAngleX: -12, ParamEyeLOpen: 0 }, { summary: 'Look' }),
      ],
    });
    expect(idle.kind).toBe('idle');
    expect(click.name).toBe('Look');
    const events: (string | null)[] = [];
    const player = new ModelMotionPlayer((id) => events.push(id));
    player.setIdle([idle, click]);
    const run = (n: number, auto = true) => {
      let frame!: { eyes: boolean; params: Record<ParamId, number> };
      for (let i = 0; i < n; i++) {
        const params = { ...createDefaultParams(), ParamAngleX: 4, ParamAngleZ: 10 };
        frame = { eyes: player.sample(params, 1 / 60, auto), params };
      }
      return frame;
    };
    expect(run(30).params.ParamAngleX).toBe(7);
    player.play(click);
    const shot = run(15);
    expect(shot.eyes).toBe(true);
    expect(shot.params.ParamAngleX).toBe(-12);
    expect(shot.params.ParamAngleZ).toBe(10);
    expect(shot.params.ParamEyeLOpen).toBe(0);
    const after = run(78);
    expect(events).toEqual(['look', null]);
    expect(after.eyes).toBe(false);
    expect(after.params.ParamAngleX).toBe(7);
    expect(run(30, false).params.ParamAngleX).toBe(4);
  });

  it('tolerates missing, invalid, and unknown motion parameters without corrupting a pose', () => {
    expect(parseModelMotions(null)).toEqual([]);
    expect(
      parseModelMotions({
        motions: [
          motion('broken', { ParamAngleX: '20' }),
          motion('wrong', { ParamAngleY: 0 }, { durationSec: '1' }),
          motion('missing', null),
          motion('long', { ParamAngleY: 12 }, { durationSec: Infinity }),
          motion('invalid', { ParamAngleY: Number.NaN }),
          motion('empty', []),
          motion('', {}),
        ],
      })
    ).toEqual([]);

    const [click] = parseModelMotions({
      motions: [motion('ok', { ParamAngleY: 13, ParamUnknown: 10, constructor: 0 })],
    });
    const player = new ModelMotionPlayer();
    player.play(click);
    const pose = createDefaultParams();
    player.sample(pose, 0.2, true);
    expect(pose.ParamAngleY).toBe(13);
    expect(Object.hasOwn(pose, 'ParamUnknown')).toBe(false);
    expect(Object.hasOwn(pose, 'constructor')).toBe(false);
  });
});

it('parameters added later keep the place of the older ones', () => {
  const ids = PARAM_DEFINITIONS.map((d) => d.id);
  expect(ids.slice(-4)).toEqual(['ParamEyeHeart', 'ParamPose', 'ParamPoseB', 'ParamSkirtSway2']);
  expect(new Set(ids).size).toBe(ids.length);
});
