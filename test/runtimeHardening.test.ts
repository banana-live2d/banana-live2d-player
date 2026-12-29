import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  CuteRigPlayer,
  Live2DPhysicsEngine,
  loadRigFromUrl,
  parseRigManifest,
  type PlayerRendererLike,
  type RigManifest,
} from '../src/index.ts';
import {
  AudioLipSyncAnalyzer,
  analyserSmoothingTauSec,
  analyzeAudioBuffer,
  buildVisemeTimelineSync,
  createLiveFormantCues,
  createLiveFormantTracker,
  extractLiveFormantCuesInto,
  sampleAudioFrame,
  spectrumBinsThroughHz,
} from '../src/lipsync.ts';
import {
  DeviceGyroTracker,
  computeEyeAndGazeParams,
  computeGravityTiltFromAccel,
  createWebcamFramePacer,
  projectAccelToScreen,
  shouldPaceWebcamFrame,
} from '../src/tracking.ts';
import { OneEuroFilter } from '../src/engine/bezierWarp.ts';
import { ModelMotionPlayer, parseModelMotions } from '../src/engine/modelMotions.ts';
import { createDefaultPhysicsConfig } from '../src/sdk/player.ts';
import { createDefaultParams } from '../src/types/live2d.ts';
import { createMic, tone } from './helpers/fakeMic.ts';
import { openPromise } from './helpers/fakePage.ts';
import { plugInPhone } from './helpers/fakePhone.ts';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';

const nonFinite = (values: object) =>
  Object.entries(values).filter(
    ([, value]) => typeof value === 'number' && !Number.isFinite(value)
  );

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function namedRig(modelName: string): RigManifest {
  return parseRigManifest({ ...createSyntheticRigRaw(), modelName }, modelName as never);
}

/** A player whose renderer finishes each load, or not, when the test says so. */
function createPlayerWithManualLoads(options: { fetch?: typeof fetch } = {}) {
  let shown: RigManifest | null = null;
  const loads = new Map<RigManifest, { show: () => void; done: () => void; fail: () => void }>();
  const renderer = {
    loadRig(manifest: RigManifest) {
      const load = openPromise();
      loads.set(manifest, {
        show: () => (shown = manifest),
        done: () => load.resolve(),
        fail: () => load.reject(new Error(`cannot load ${manifest.modelName}`)),
      });
      return load.promise;
    },
    getManifest: () => shown,
    updatePartState() {},
    render() {},
    dispose() {},
  };
  const player = new CuteRigPlayer(null, { renderer, cursorFollow: false, ...options });
  return {
    player,
    /** Starts a load. `ends` settles it and waits until the player has seen the outcome. */
    begin(manifest: RigManifest) {
      const outcome = player.loadManifest(manifest).then(
        () => 'loaded',
        (error: Error) => error.message
      );
      const { show, done, fail } = loads.get(manifest)!;
      return {
        show,
        async ends(how: 'done' | 'failed') {
          (how === 'done' ? done : fail)();
          return outcome;
        },
      };
    },
    contextLost: () => void (shown = null),
  };
}

describe('loads that overlap in the player', () => {
  const [a, b, c] = ['A', 'B', 'C'].map(namedRig);

  it('keeps the newest rig when an older load ends after it', async () => {
    const { player, begin } = createPlayerWithManualLoads();
    const older = begin(a);
    const newer = begin(b);
    newer.show();
    await newer.ends('done');
    expect(player.getManifest()).toBe(b);
    await older.ends('done');
    expect(player.getManifest()).toBe(b);
  });

  it('keeps its rig when the renderer skips a load because the context is lost', async () => {
    const { player, begin, contextLost } = createPlayerWithManualLoads();
    const first = begin(a);
    first.show();
    await first.ends('done');
    const skipped = begin(b);
    contextLost();
    await skipped.ends('done');
    expect(player.getManifest()).toBe(a);
  });

  it.each([
    ['before', ['a', 'b']],
    ['after', ['b', 'a']],
  ])('goes to the rig on screen when it ends %s a newer load fails', async (_name, order) => {
    const { player, begin } = createPlayerWithManualLoads();
    const loadA = begin(a);
    loadA.show();
    const loadB = begin(b);
    for (const [i, which] of order.entries()) {
      // While a load is open its rig may still come, so nothing is settled yet.
      if (i > 0) expect(player.getManifest()).toBeNull();
      if (which === 'a') expect(await loadA.ends('done')).toBe('loaded');
      else expect(await loadB.ends('failed')).toBe('cannot load B');
    }
    expect(player.getManifest()).toBe(a);
  });

  it.each(['abc', 'acb', 'bac', 'bca', 'cab', 'cba'])(
    'settles on the last rig only, whatever the order of ending (%s)',
    async (order) => {
      const { player, begin } = createPlayerWithManualLoads();
      const open = { a: begin(a), b: begin(b), c: begin(c) };
      open.a.show();
      let expected: RigManifest | null = null;
      for (const which of order as Iterable<'a' | 'b' | 'c'>) {
        if (which === 'c') {
          open.c.show();
          expected = c;
        }
        await open[which].ends(which === 'b' ? 'failed' : 'done');
        expect(player.getManifest()).toBe(expected);
      }
    }
  );

  it('cancels a download when another rig is loaded meanwhile', async () => {
    const download = openPromise<Response>();
    const fetchRig = vi.fn((_url: unknown, _init?: RequestInit) => download.promise);
    const { player, begin } = createPlayerWithManualLoads({ fetch: fetchRig as typeof fetch });
    const fromUrl = player.loadRigUrl('https://rigs.test/b/rig.json');
    const signal = fetchRig.mock.calls[0][1]!.signal!;
    expect(signal.aborted).toBe(false);

    const direct = begin(a);
    expect(signal.aborted).toBe(true);
    direct.show();
    await direct.ends('done');
    download.resolve(Response.json(createSyntheticRigRaw()));
    await expect(fromUrl).rejects.toMatchObject({ name: 'AbortError' });
    expect(player.getManifest()).toBe(a);
  });

  it.each(['fetch', 'json'])('loadRigFromUrl() notices an abort during %s', async (during) => {
    const controller = new AbortController();
    const abortIn = (step: string) => {
      if (step === during) controller.abort();
    };
    const loading = loadRigFromUrl('https://rigs.test/rig.json', {
      signal: controller.signal,
      fetch: async () => {
        abortIn('fetch');
        const response = Response.json({});
        response.json = async () => {
          abortIn('json');
          return createSyntheticRigRaw();
        };
        return response;
      },
    });
    await expect(loading).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('player animation loop', () => {
  it('stays a single loop when render() pauses and resumes the player', () => {
    const frames = new Map<number, FrameRequestCallback>();
    let lastId = 0;
    vi.stubGlobal('requestAnimationFrame', (run: FrameRequestCallback) => {
      frames.set(++lastId, run);
      return lastId;
    });
    vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id));
    const nextFrame = (now: number) => {
      const due = [...frames.values()];
      frames.clear();
      for (const run of due) run(now);
    };

    const render = vi.fn(() => {
      player.pause();
      player.play();
    });
    const renderer = { async loadRig() {}, updatePartState() {}, render, dispose() {} };
    const player: CuteRigPlayer = new CuteRigPlayer(null, {
      renderer: renderer satisfies PlayerRendererLike,
      cursorFollow: false,
    });
    player.play();
    for (let i = 1; i <= 4; i++) {
      nextFrame(i * 16);
      expect(render).toHaveBeenCalledTimes(i);
      expect(frames.size).toBe(1);
    }
    player.pause();
    expect(frames.size).toBe(0);
    player.destroy();
  });
});

describe('phone tilt', () => {
  beforeEach(() => void vi.useFakeTimers());

  /** A started tracker on a phone. `whenRead` is what the app does on the first reading. */
  async function trackPhone(whenRead?: (gyro: DeviceGyroTracker) => void) {
    const phone = plugInPhone();
    const gyro = new DeviceGyroTracker();
    await gyro.start({ onFirstReading: () => whenRead?.(gyro) });
    return { ...phone, gyro };
  }

  const angleX = (gyro: DeviceGyroTracker, dt = 0.05) => gyro.step(dt).params.ParamAngleX;

  it.each(['stop()', 'another start()'])(
    'reports a permission prompt overtaken by %s as cancelled',
    async (overtakenBy) => {
      const prompts = [openPromise<'granted'>(), openPromise<'granted'>()];
      let asked = 0;
      const { window } = plugInPhone(() => prompts[asked++].promise);
      const gyro = new DeviceGyroTracker();
      const first = gyro.start();
      const second = overtakenBy === 'stop()' ? gyro.stop() : gyro.start();
      prompts[0].resolve('granted');
      expect(await first).toEqual({ ok: false, reason: 'cancelled' });
      expect(gyro.isRunning()).toBe(false);
      expect(window.listenersOf('deviceorientation')).toBe(0);

      const next = second ?? gyro.start();
      prompts[1].resolve('granted');
      expect(await next).toEqual({ ok: true });
      expect(gyro.isRunning()).toBe(true);
      gyro.stop();
    }
  );

  it('waits for a sensor reading only while the page is visible', async () => {
    const { page } = plugInPhone();
    page.hidden = true;
    const gyro = new DeviceGyroTracker();
    const onUnavailable = vi.fn();
    await gyro.start({ onUnavailable, timeoutMs: 300 });
    expect(vi.getTimerCount()).toBe(0);
    page.show();
    vi.advanceTimersByTime(200);
    page.hide();
    expect(vi.getTimerCount()).toBe(0);
    page.show();
    vi.advanceTimersByTime(299);
    expect(onUnavailable).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(onUnavailable).toHaveBeenCalledTimes(1);
    expect(gyro.isRunning()).toBe(false);
    expect(page.listenersOf('visibilitychange')).toBe(0);
  });

  it('leaves no timer and no listener behind on stop()', async () => {
    const { gyro, page, window } = await trackPhone();
    expect(vi.getTimerCount()).toBe(1);
    gyro.stop();
    expect(vi.getTimerCount()).toBe(0);
    expect(page.listenersOf('visibilitychange')).toBe(0);
    expect(window.listenersOf('deviceorientation')).toBe(0);
  });

  it('can be stopped by its own first reading without keeping it as neutral', async () => {
    const { gyro, hold } = await trackPhone((tracker) => tracker.stop());
    hold(50, 25);
    expect(gyro.isRunning()).toBe(false);
    expect(angleX(gyro)).toBe(0);

    await gyro.start();
    hold(10, -30);
    expect(angleX(gyro)).toBe(0);
    gyro.stop();
  });

  it('can be started again by its own first reading, and takes neutral from the next one', async () => {
    const { gyro, hold } = await trackPhone((tracker) => void tracker.start());
    hold(50, 25);
    hold(10, -30);
    expect(gyro.isRunning()).toBe(true);
    expect(angleX(gyro)).toBe(0);
    gyro.stop();
  });

  it('can be calibrated by its own first reading', async () => {
    const { gyro, hold } = await trackPhone((tracker) => tracker.calibrateNeutral());
    hold(40, 30);
    expect(angleX(gyro)).toBe(0);
    hold(40, 0);
    expect(angleX(gyro)).toBeLessThan(-1);
    gyro.stop();
  });

  it('moves smoothly while the phone passes the upright position', async () => {
    const { gyro, hold } = await trackPhone();
    // One small movement; the sensor's angles jump by 178 degrees where beta passes 90.
    hold(89, 89);
    hold(91, -89);
    expect(Math.abs(angleX(gyro))).toBeLessThan(1);
    gyro.stop();

    const [before, after] = [-0.02, 0.02].map((z) => computeGravityTiltFromAccel(0.02, 9.8, z)!);
    expect(Math.abs(before.rollDeg - after.rollDeg)).toBeLessThan(1);
    expect(nonFinite(projectAccelToScreen(3, -4, NaN))).toEqual([]);
  });

  it('goes on moving through a frame of unknown length', async () => {
    const { gyro, hold } = await trackPhone();
    hold(0, 0);
    hold(0, 40);
    const angles = [0.016, NaN, 0.016].map((dt) => angleX(gyro, dt));
    expect(angles[0]).toBeGreaterThan(0);
    expect(angles[1]).toBeGreaterThan(angles[0]);
    expect(angles[2]).toBeGreaterThan(angles[1]);
    gyro.stop();
  });

  it.each([1, -1])(
    'tilts the same way from exactly on its side as from nearly (%i)',
    async (side) => {
      const { gyro, hold } = await trackPhone();
      const tiltFrom = async (gamma: number) => {
        await gyro.start();
        hold(0, side * gamma);
        hold(0, side * 75);
        const tilt = angleX(gyro);
        gyro.stop();
        return tilt;
      };
      const [exact, nearly] = [await tiltFrom(90), await tiltFrom(89.9)];
      expect(Math.abs(nearly)).toBeGreaterThan(1);
      expect(Math.abs(exact - nearly)).toBeLessThan(0.3);
    }
  );
});

describe('microphone lip sync', () => {
  it('ends at once, and says so once, when the microphone is already gone', async () => {
    const mic = createMic({ trackState: 'ended' });
    const analyzer = new AudioLipSyncAnalyzer(mic.wiring);
    const onEnded = vi.fn();
    await analyzer.start(onEnded);
    expect(onEnded).toHaveBeenCalledTimes(1);
    expect(mic.track.stop).toHaveBeenCalledTimes(1);
    expect(mic.contextState).toBe('closed');
    expect(analyzer.isRunning()).toBe(false);
  });

  it('treats settings that are not numbers as the defaults', async () => {
    const listen = async (settings: { smoothing?: number; sensitivity?: number }) => {
      const mic = createMic();
      const analyzer = new AudioLipSyncAnalyzer(mic.wiring);
      await analyzer.start();
      return mic.play(analyzer, tone(0.15), 0.2, settings);
    };
    const broken = await listen({ smoothing: NaN, sensitivity: NaN });
    expect(broken.at(-1)).toBeGreaterThan(0.3);
    expect(broken).toEqual(await listen({}));
  });
});

describe('numbers that are not finite', () => {
  it('do not get into the sound analysis', () => {
    for (const constant of [0, 1, NaN]) {
      const tau = analyserSmoothingTauSec(constant);
      expect(tau).toBeGreaterThan(0);
      expect(tau).toBeLessThan(Infinity);
    }
    expect(spectrumBinsThroughHz(5000, 0, 0)).toBe(0);

    const cues = createLiveFormantCues();
    const formants = createLiveFormantTracker();
    const spectrum = Float32Array.from({ length: 512 }, (_, i) => (i % 40 ? Infinity : NaN));
    extractLiveFormantCuesInto(cues, spectrum, 48000, formants, 16667);
    expect([...nonFinite(cues), ...nonFinite(formants)]).toEqual([]);

    const samples = new Float32Array(8000).fill(0.3);
    samples[3] = NaN;
    samples[4000] = -Infinity;
    const recording = { sampleRate: 16000, length: 8000, numberOfChannels: 1 };
    const analysis = analyzeAudioBuffer({
      ...recording,
      getChannelData: () => samples,
    } as unknown as AudioBuffer);
    expect(analysis.energy.every(Number.isFinite)).toBe(true);
    expect(sampleAudioFrame(analysis, 100).energy).toBeGreaterThan(0);
    for (const [change, ms] of [
      [{}, NaN],
      [{ durationMs: NaN }, 100],
      [{ hopMs: 0 }, 100],
    ] as const)
      expect(sampleAudioFrame({ ...analysis, ...change }, ms).energy).toBe(0);

    const { totalMs } = buildVisemeTimelineSync('hello', NaN);
    expect(totalMs).toBe(buildVisemeTimelineSync('hello').totalMs);
  });

  it('do not stick in the smoothing filter', () => {
    const filter = new OneEuroFilter(1.6, 0.06);
    const twin = new OneEuroFilter(1.6, 0.06);
    filter.filter(4, 1 / 60);
    twin.filter(4, 1 / 60);
    filter.setParams(NaN, Infinity);
    expect(filter.filter(NaN, 1 / 60)).toBe(4);
    expect(filter.filter(6, NaN)).toBe(4);
    expect(filter.filter(6, 1 / 60)).toBe(twin.filter(6, 1 / 60));
  });

  it('do not get into the physics, and shaking the head keeps the ears in range', () => {
    const engine = new Live2DPhysicsEngine();
    engine.setChains(namedRig('Shaken').physics, Infinity);
    const settings = createDefaultPhysicsConfig({ autoBlink: false, hairDamping: 0.5 });
    const broken = { ...settings, breathSpeed: NaN, breathAmp: NaN };
    const glow = { ...createDefaultParams(), ParamCatEarGlow: NaN };
    expect(nonFinite(engine.update(NaN, glow, broken, false))).toEqual([]);

    let widest = 0;
    for (let i = 0; i < 90; i++) {
      const nod = { ...createDefaultParams(), ParamAngleY: i % 2 ? 25 : -25 };
      const pose = engine.update(1 / 30, nod, settings, false);
      expect(nonFinite(pose)).toEqual([]);
      widest = Math.max(widest, Math.abs(pose.ParamCatEarBounce));
    }
    expect(widest).toBeGreaterThan(0);
    expect(widest).toBeLessThanOrEqual(1.35);
  });

  it('do not get into the eyes', () => {
    const still = { wideL: 0, wideR: 0, lookInL: 0, lookInR: 0, lookUp: 0, lookDown: 0 };
    for (const petMode of [true, false]) {
      const eyes = computeEyeAndGazeParams({
        ...still,
        blinkL: NaN,
        blinkR: 0.1,
        lookOutL: NaN,
        lookOutR: 0.5,
        eyeSensitivity: NaN,
        mirror: true,
        petMode,
      });
      expect(nonFinite(eyes)).toEqual([]);
      expect(eyes.eyeROpen).toBeGreaterThanOrEqual(1);
      expect(eyes.gazeX).toBeGreaterThan(0);
    }
  });

  it('and negative times do not move a model motion', () => {
    const [sway] = parseModelMotions({
      motions: [
        {
          id: 'sway',
          name: 'Sway',
          kind: 'idle',
          durationSec: 2,
          keyframes: [{ params: { ParamAngleX: 0 } }, { params: { ParamAngleX: 20 } }],
        },
      ],
    });
    const motions = new ModelMotionPlayer();
    motions.setIdle([sway]);
    const angleAfter = (dt: number) => {
      const pose = createDefaultParams();
      motions.sample(pose, dt, true);
      return pose.ParamAngleX;
    };
    const reached = angleAfter(0.5);
    expect(reached).toBeGreaterThan(0);
    expect(angleAfter(NaN)).toBe(reached);
    expect(angleAfter(-0.3)).toBe(reached);
    expect(angleAfter(0.1)).toBeGreaterThan(reached);
  });

  it('do not disturb the webcam frame pacer', () => {
    const pacer = createWebcamFramePacer();
    const passes = [0, 20, NaN, 40, 60, 80].map((now) => shouldPaceWebcamFrame(pacer, now, 30));
    expect(passes).toEqual([true, false, false, true, false, true]);
    expect(nonFinite(pacer)).toEqual([]);
  });
});
