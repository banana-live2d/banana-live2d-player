import { describe, expect, it, vi } from 'vitest';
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
  createLiveFormantCues,
  createLiveFormantTracker,
  extractLiveFormantCuesInto,
  sampleAudioFrame,
  spectrumBinsThroughHz,
} from '../src/engine/audioLipSync.ts';
import { OneEuroFilter } from '../src/engine/bezierWarp.ts';
import { WebcamFaceTracker, mapWebcamHeadAngles } from '../src/engine/faceTracker.ts';
import {
  DeviceGyroTracker,
  computeGravityTiltFromAccel,
  projectAccelToScreen,
} from '../src/engine/gyroTracker.ts';
import { IPhoneVtsTracker } from '../src/engine/iphoneTracker.ts';
import { ModelMotionPlayer, parseModelMotions } from '../src/engine/modelMotions.ts';
import { computeEyeAndGazeParams } from '../src/engine/petFaceCompensation.ts';
import { buildVisemeTimelineSync } from '../src/engine/viseme.ts';
import { createWebcamFramePacer, shouldPaceWebcamFrame } from '../src/engine/webcamFramePacing.ts';
import { createDefaultParams, createDefaultTrackingConfig } from '../src/types/live2d.ts';
import { createSyntheticRigRaw } from './helpers/syntheticRig.ts';

function makeRig(name: string): RigManifest {
  const raw = createSyntheticRigRaw();
  raw.modelName = name;
  return parseRigManifest(raw, name as never);
}

class Deferred<T = void> {
  public readonly promise: Promise<T>;
  public resolve!: (value: T | PromiseLike<T>) => void;
  public reject!: (reason?: unknown) => void;
  constructor() {
    this.promise = new Promise<T>((resolve, reject) => {
      this.resolve = resolve;
      this.reject = reject;
    });
  }
}

describe('CuteRigPlayer and loader lifecycle hardening', () => {
  it('ignores superseded loadManifest completions and renderer context-loss no-ops', async () => {
    const rigA = makeRig('RigA');
    const rigB = makeRig('RigB');
    const pendingB = new Deferred<void>();
    let rendererManifest: RigManifest | null = null;
    let loadCalls = 0;

    const renderer: PlayerRendererLike & { getManifest: () => RigManifest | null } = {
      async loadRig(manifest) {
        loadCalls += 1;
        if (loadCalls === 1) {
          await pendingB.promise;
          return; // simulates silent return when superseded
        }
        rendererManifest = manifest;
      },
      getManifest() {
        return rendererManifest;
      },
      updatePartState() {},
      render() {},
      dispose() {},
    };

    const player = new CuteRigPlayer(null, {
      renderer,
      autoBlink: false,
      autoBreath: false,
      cursorFollow: false,
    });

    const loadB = player.loadManifest(rigB);
    await player.loadManifest(rigA);
    expect(player.getManifest()).toBe(rigA);

    pendingB.resolve();
    await loadB;
    expect(player.getManifest()).toBe(rigA);

    // Simulate renderer silently skipping loadRig while context is lost
    renderer.loadRig = async () => {
      rendererManifest = null;
    };
    await player.loadManifest(rigB);
    expect(player.getManifest()).toBe(rigA);
    player.destroy();
  });

  it('reconciles player manifest when a newer loadManifest throws after an earlier load activated', async () => {
    const rigA = makeRig('RigA');
    const rigB = makeRig('RigB');
    const rigC = makeRig('RigC');

    // Case 1: A resolves before B throws before activating in renderer
    {
      const pendingA = new Deferred<void>();
      const pendingB = new Deferred<void>();
      let rendererManifest: RigManifest | null = null;
      const player = new CuteRigPlayer(null, {
        autoBlink: false,
        autoBreath: false,
        cursorFollow: false,
        renderer: {
          async loadRig(manifest) {
            if (manifest === rigA) {
              rendererManifest = rigA;
              await pendingA.promise;
              return;
            }
            await pendingB.promise;
            throw new Error('rig B failed');
          },
          getManifest() {
            return rendererManifest;
          },
          updatePartState() {},
          render() {},
          dispose() {},
        } as PlayerRendererLike,
      });

      const loadA = player.loadManifest(rigA);
      const loadB = player.loadManifest(rigB);
      pendingA.resolve();
      await loadA;
      expect(player.getManifest()).toBeNull();

      pendingB.reject(new Error('rig B failed'));
      await expect(loadB).rejects.toThrow('rig B failed');
      expect(player.getManifest()).toBe(rigA);
      player.destroy();
    }

    // Case 2: B throws before A resolves; A reconciles once in-flight count hits 0
    {
      const pendingA = new Deferred<void>();
      const pendingB = new Deferred<void>();
      let rendererManifest: RigManifest | null = null;
      const player = new CuteRigPlayer(null, {
        autoBlink: false,
        autoBreath: false,
        cursorFollow: false,
        renderer: {
          async loadRig(manifest) {
            if (manifest === rigA) {
              rendererManifest = rigA;
              await pendingA.promise;
              return;
            }
            await pendingB.promise;
            throw new Error('rig B failed early');
          },
          getManifest() {
            return rendererManifest;
          },
          updatePartState() {},
          render() {},
          dispose() {},
        } as PlayerRendererLike,
      });

      const loadA = player.loadManifest(rigA);
      const loadB = player.loadManifest(rigB);
      pendingB.resolve();
      await expect(loadB).rejects.toThrow('rig B failed early');
      expect(player.getManifest()).toBeNull();

      pendingA.resolve();
      await loadA;
      expect(player.getManifest()).toBe(rigA);
      player.destroy();
    }

    // Case 3: B throws while C is still in flight; player waits for C instead of committing A early
    {
      const pendingA = new Deferred<void>();
      const pendingB = new Deferred<void>();
      const pendingC = new Deferred<void>();
      let rendererManifest: RigManifest | null = null;
      const player = new CuteRigPlayer(null, {
        autoBlink: false,
        autoBreath: false,
        cursorFollow: false,
        renderer: {
          async loadRig(manifest) {
            if (manifest === rigA) {
              rendererManifest = rigA;
              await pendingA.promise;
              return;
            }
            if (manifest === rigB) {
              await pendingB.promise;
              throw new Error('rig B failed');
            }
            await pendingC.promise;
            rendererManifest = rigC;
          },
          getManifest() {
            return rendererManifest;
          },
          updatePartState() {},
          render() {},
          dispose() {},
        } as PlayerRendererLike,
      });

      const loadA = player.loadManifest(rigA);
      const loadB = player.loadManifest(rigB);
      const loadC = player.loadManifest(rigC);
      pendingA.resolve();
      await loadA;
      pendingB.resolve();
      await expect(loadB).rejects.toThrow('rig B failed');
      expect(player.getManifest()).toBeNull();

      pendingC.resolve();
      await loadC;
      expect(player.getManifest()).toBe(rigC);
      player.destroy();
    }
  });

  it('aborts in-flight loadRigUrl when a newer loadManifest starts', async () => {
    const rigA = makeRig('RigA');
    const rigB = makeRig('RigB');
    let aborted = false;
    const fetchDone = new Deferred<Response>();
    const renderer: PlayerRendererLike = {
      async loadRig() {},
      updatePartState() {},
      render() {},
      dispose() {},
    };
    const player = new CuteRigPlayer(null, {
      renderer,
      autoBlink: false,
      autoBreath: false,
      cursorFollow: false,
      fetch: (_url, init) => {
        init?.signal?.addEventListener('abort', () => {
          aborted = true;
        });
        return fetchDone.promise;
      },
    });

    const urlLoad = player.loadRigUrl('https://example.test/b/rig.json');
    await player.loadManifest(rigA);
    expect(aborted).toBe(true);

    fetchDone.resolve(
      new Response(JSON.stringify(createSyntheticRigRaw()), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    );
    await expect(urlLoad).rejects.toMatchObject({ name: 'AbortError' });
    expect(player.getManifest()).toBe(rigA);
    expect(player.getManifest()).not.toBe(rigB);
    player.destroy();
  });

  it('does not leak duplicate RAF loops when pause+play runs reentrantly inside render()', () => {
    const prevRaf = globalThis.requestAnimationFrame;
    const prevCancel = globalThis.cancelAnimationFrame;
    let nextId = 1;
    const queue = new Map<number, FrameRequestCallback>();

    globalThis.requestAnimationFrame = (cb) => {
      const id = nextId++;
      queue.set(id, cb);
      return id;
    };
    globalThis.cancelAnimationFrame = (id) => {
      queue.delete(id);
    };

    try {
      let triggered = false;
      let player!: CuteRigPlayer;
      player = new CuteRigPlayer(null, {
        autoBlink: false,
        autoBreath: false,
        cursorFollow: false,
        renderer: {
          async loadRig() {},
          updatePartState() {},
          render() {
            if (!triggered) {
              triggered = true;
              player.pause();
              player.play();
            }
          },
          dispose() {},
        },
      });

      player.play();
      expect(queue.size).toBe(1);
      const [[id, cb]] = Array.from(queue.entries());
      queue.delete(id);
      cb(16);
      expect(queue.size).toBe(1);

      player.pause();
      expect(queue.size).toBe(0);
      player.destroy();
    } finally {
      globalThis.requestAnimationFrame = prevRaf;
      globalThis.cancelAnimationFrame = prevCancel;
    }
  });

  it('loadRigFromUrl throws AbortError when signal aborts after fetch or json resolves', async () => {
    const ctrl1 = new AbortController();
    await expect(
      loadRigFromUrl('https://example.test/rig.json', {
        signal: ctrl1.signal,
        fetch: async () => {
          ctrl1.abort();
          return new Response('{}', { status: 200 });
        },
      })
    ).rejects.toMatchObject({ name: 'AbortError' });

    const ctrl2 = new AbortController();
    await expect(
      loadRigFromUrl('https://example.test/rig.json', {
        signal: ctrl2.signal,
        fetch: async () =>
          ({
            ok: true,
            status: 200,
            async json() {
              ctrl2.abort();
              return createSyntheticRigRaw();
            },
          }) as Response,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('WebcamFaceTracker hardening', () => {
  it('wraps +/-180 deg seams in mapWebcamHeadAngles', () => {
    const res = mapWebcamHeadAngles(
      { yaw: -175, pitch: -175, roll: -175 },
      { yaw: 175, pitch: 175, roll: 175 },
      1,
      false
    );
    expect(res.yawDeg).toBeCloseTo(11.8, 5);
    expect(res.pitchDeg).toBeCloseTo(-12.8, 5);
    expect(res.rollDeg).toBeCloseTo(-10.8, 5);
  });

  it('guards attachVideo A-B-A play rejections and duplicate rVFC watcher callbacks', async () => {
    const tracker = new WebcamFaceTracker();
    const raw = tracker as unknown as Record<string, unknown>;
    raw.stream = { getTracks: () => [{ stop() {} }] };

    const rejectPlay1 = new Deferred<void>();
    let playCall = 0;
    const makeVideo = (isV1: boolean) => {
      const cbs: VideoFrameRequestCallback[] = [];
      return {
        readyState: 4,
        videoWidth: 640,
        videoHeight: 480,
        currentTime: 0,
        srcObject: null,
        ownerDocument: null,
        async play() {
          if (isV1 && playCall++ === 0) {
            await rejectPlay1.promise;
          }
        },
        requestVideoFrameCallback(cb: VideoFrameRequestCallback) {
          cbs.push(cb);
          return cbs.length;
        },
        cancelVideoFrameCallback() {},
        cbs,
      };
    };

    const v1 = makeVideo(true);
    const v2 = makeVideo(false);

    const p1 = tracker.attachVideo(v1 as unknown as HTMLVideoElement);
    await tracker.attachVideo(v2 as unknown as HTMLVideoElement);
    await tracker.attachVideo(v1 as unknown as HTMLVideoElement);
    rejectPlay1.reject(new Error('AbortError: interrupted'));
    await expect(p1).resolves.toBeUndefined();

    // Restarting on the same element when cancelVideoFrameCallback is a no-op must ignore old callbacks.
    const oldCb = v1.cbs[0];
    tracker.stop();
    raw.stream = { getTracks: () => [{ stop() {} }] };
    await tracker.attachVideo(v1 as unknown as HTMLVideoElement);
    const currentCb = v1.cbs[1];
    const before = raw.videoFrameSeq as number;
    oldCb(10, {} as VideoFrameCallbackMetadata);
    expect(raw.videoFrameSeq).toBe(before);
    currentCb(20, {} as VideoFrameCallbackMetadata);
    expect(raw.videoFrameSeq).toBe(before + 1);
    tracker.stop();
  });

  it('stops immediately and calls onEnded when a video track is already ended', async () => {
    const tracker = new WebcamFaceTracker();
    const stopSpy = vi.fn();
    const onEnded = vi.fn();
    const prevMediaDevices = navigator.mediaDevices;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: async () => ({
          getTracks: () => [{ stop: stopSpy }],
          getVideoTracks: () => [{ readyState: 'ended', stop: stopSpy, addEventListener() {} }],
        }),
      },
    });
    const raw = tracker as unknown as Record<string, unknown>;
    raw.initLandmarker = async () => {};
    try {
      await tracker.start(
        {
          srcObject: null,
          ownerDocument: null,
          async play() {},
        } as unknown as HTMLVideoElement,
        undefined,
        onEnded
      );
      expect(onEnded).toHaveBeenCalledTimes(1);
      expect(stopSpy).toHaveBeenCalledTimes(1);
      expect(tracker.isRunning()).toBe(false);
    } finally {
      Object.defineProperty(navigator, 'mediaDevices', {
        configurable: true,
        value: prevMediaDevices,
      });
    }
  });

  it('keeps outputs finite when config.smoothing is NaN', () => {
    const tracker = new WebcamFaceTracker();
    const raw = tracker as unknown as Record<string, unknown>;
    raw.running = true;
    raw.video = { readyState: 4, videoWidth: 640, videoHeight: 480, currentTime: 1 };
    raw.landmarker = {
      detectForVideo: () => ({
        faceLandmarks: [[{ x: 0.5, y: 0.5, z: 0 }]],
        faceBlendshapes: [{ categories: [{ categoryName: 'jawOpen', score: 0.3 }] }],
        facialTransformationMatrixes: [
          {
            rows: 4,
            columns: 4,
            data: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -40, 1]),
          },
        ],
      }),
    };
    const cfg = { ...createDefaultTrackingConfig({ mode: 'webcam' }), smoothing: Number.NaN };
    const res = tracker.step(cfg);
    expect(Number.isFinite(res.params?.ParamMouthOpenY)).toBe(true);
    expect(Number.isFinite(res.params?.ParamAngleX)).toBe(true);
  });
});

describe('AudioLipSync hardening', () => {
  it('stops immediately when an audio track is already ended', async () => {
    const stopSpy = vi.fn();
    const onEnded = vi.fn();
    class MockAudioCtx {
      state = 'running';
      sampleRate = 48000;
      resume = async () => {};
      close = async () => {
        this.state = 'closed';
      };
      createMediaStreamSource = () => ({ connect() {}, disconnect() {} });
      createAnalyser = () => ({
        fftSize: 1024,
        frequencyBinCount: 512,
        disconnect() {},
        getByteTimeDomainData(buf: Uint8Array) {
          buf.fill(128);
        },
      });
    }
    const analyzer = new AudioLipSyncAnalyzer({
      audioContextCtor: MockAudioCtx as unknown as typeof AudioContext,
      getUserMedia: async () =>
        ({
          getTracks: () => [{ stop: stopSpy }],
          getAudioTracks: () => [{ readyState: 'ended', stop: stopSpy, addEventListener() {} }],
        }) as unknown as MediaStream,
    });
    await analyzer.start(onEnded);
    expect(onEnded).toHaveBeenCalledTimes(1);
    expect(stopSpy).toHaveBeenCalledTimes(1);
    expect(analyzer.isRunning()).toBe(false);
  });

  it('guards NaN smoothing/sensitivity, DSP edge cases, and non-finite samples', async () => {
    class MockAudioCtx {
      state = 'running';
      sampleRate = 48000;
      resume = async () => {};
      close = async () => {
        this.state = 'closed';
      };
      createMediaStreamSource = () => ({ connect() {}, disconnect() {} });
      createAnalyser = () => ({
        fftSize: 256,
        frequencyBinCount: 128,
        disconnect() {},
        getByteTimeDomainData(buf: Uint8Array) {
          for (let i = 0; i < buf.length; i++) {
            buf[i] = Math.round(128 + Math.sin(i * 0.4) * 50);
          }
        },
      });
    }
    const analyzer = new AudioLipSyncAnalyzer({
      audioContextCtor: MockAudioCtx as unknown as typeof AudioContext,
      getUserMedia: async () =>
        ({
          getTracks: () => [{ stop() {} }],
          getAudioTracks: () => [{ addEventListener() {} }],
        }) as unknown as MediaStream,
    });
    await analyzer.start();
    const bad = analyzer.getMouthOpen({
      dtSec: 1 / 60,
      smoothing: Number.NaN,
      sensitivity: Number.NaN,
    });
    expect(Number.isFinite(bad)).toBe(true);
    const recovered = analyzer.getMouthOpen({ dtSec: 1 / 60, smoothing: 0.35, sensitivity: 1 });
    expect(Number.isFinite(recovered)).toBe(true);
    analyzer.stop();

    expect(Number.isFinite(analyserSmoothingTauSec(1))).toBe(true);
    expect(Number.isFinite(analyserSmoothingTauSec(0))).toBe(true);
    expect(Number.isFinite(analyserSmoothingTauSec(Number.NaN))).toBe(true);
    expect(spectrumBinsThroughHz(4000, 0, 0)).toBe(0);

    const tracker = createLiveFormantTracker();
    const cues = createLiveFormantCues();
    const freqDb = new Float32Array(512).fill(Number.POSITIVE_INFINITY);
    freqDb[10] = Number.NaN;
    extractLiveFormantCuesInto(cues, freqDb, 48000, tracker, 16667);
    expect(Number.isFinite(cues.formBias)).toBe(true);
    expect(Number.isFinite(tracker.spreadMeanDb)).toBe(true);
    expect(Number.isFinite(tracker.roundMeanDb)).toBe(true);

    const samples = new Float32Array(4800);
    samples[0] = Number.NaN;
    samples.fill(0.2, 1);
    const analysis = analyzeAudioBuffer(
      {
        sampleRate: 48000,
        length: samples.length,
        numberOfChannels: 1,
        getChannelData: () => samples,
      } as unknown as AudioBuffer,
      10
    );
    expect(Number.isFinite(analysis.energy[0])).toBe(true);
    expect(sampleAudioFrame(analysis, Number.NaN).energy).toBe(0);
    expect(sampleAudioFrame({ ...analysis, durationMs: Number.NaN }, 10).energy).toBe(0);
    expect(sampleAudioFrame({ ...analysis, hopMs: 0 }, 10).energy).toBe(0);
  });
});

describe('IPhoneVtsTracker hardening', () => {
  class MockES {
    static instances: MockES[] = [];
    readyState = 1;
    private listeners = new Map<string, Array<(ev: unknown) => void>>();
    constructor(public url: string) {
      MockES.instances.push(this);
    }
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const list = this.listeners.get(type) ?? [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    emit(type: string, data?: unknown) {
      const ev =
        data === undefined ? {} : { data: typeof data === 'string' ? data : JSON.stringify(data) };
      for (const fn of this.listeners.get(type) ?? []) fn(ev);
    }
    close() {
      this.readyState = 2;
    }
  }

  function status(connected: boolean, statusSeq?: number) {
    return {
      connected,
      receiving: connected,
      iphoneIp: '192.168.1.5',
      iphonePort: 21412,
      listenPort: 11125,
      pps: connected ? 60 : 0,
      pcIps: ['192.168.1.1'],
      lastError: null,
      ...(statusSeq !== undefined ? { statusSeq } : {}),
    };
  }

  async function withBrowser(fetchImpl: typeof fetch, fn: () => Promise<void>) {
    const prevWin = globalThis.window;
    const prevEs = globalThis.EventSource;
    const prevFetch = globalThis.fetch;
    MockES.instances = [];
    Object.defineProperty(globalThis, 'window', { value: {}, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'EventSource', {
      value: MockES,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: fetchImpl,
      configurable: true,
      writable: true,
    });
    try {
      await fn();
    } finally {
      Object.defineProperty(globalThis, 'window', {
        value: prevWin,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, 'EventSource', {
        value: prevEs,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, 'fetch', {
        value: prevFetch,
        configurable: true,
        writable: true,
      });
    }
  }

  it('rejects stale probeBridge, stale statusSeq, stale connectPhone errors, re-probes on open, and clears status on unsubscribe', async () => {
    const probeDeferred = new Deferred<Response>();
    const connect1Deferred = new Deferred<Response>();
    let probeCount = 0;
    let connectCount = 0;
    let serverConnected = false;

    await withBrowser(
      (url) => {
        const u = String(url);
        if (u.includes('/status')) {
          probeCount += 1;
          if (probeCount === 1) return probeDeferred.promise;
          return Promise.resolve(
            new Response(JSON.stringify(status(serverConnected, 10)), {
              status: 200,
              headers: { 'content-type': 'application/json' },
            })
          );
        }
        if (u.includes('/connect')) {
          connectCount += 1;
          if (connectCount === 1) return connect1Deferred.promise;
          return Promise.resolve(
            new Response(JSON.stringify({ ok: true, status: status(true, 5) }), {
              status: 200,
              headers: { 'content-type': 'application/json' },
            })
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify({ ok: true, status: status(false, 6) }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        );
      },
      async () => {
        const tracker = new IPhoneVtsTracker();
        tracker.subscribe({});
        const es = MockES.instances[0];

        // Start a slow probe, then receive a live connected status + stale connect error
        const slowProbe = tracker.probeBridge();
        const c1 = tracker.connectPhone('192.168.1.5', 21412);
        const c2 = tracker.connectPhone('192.168.1.5', 21412);
        await c2;
        connect1Deferred.resolve(new Response('not json', { status: 500 }));
        await expect(c1).resolves.toMatchObject({ connected: true });

        probeDeferred.reject(new Error('network down'));
        await slowProbe;
        expect(tracker.isBridgeAvailable()).toBe(true);
        expect(tracker.getStatus().connected).toBe(true);

        // Disconnect advances statusSeq to 6; older SSE statusSeq=4 must be ignored
        await tracker.disconnectPhone();
        es.emit('status', status(true, 4));
        expect(tracker.getStatus().connected).toBe(false);

        // Reconnect after error triggers re-probe on open and syncs server state
        es.emit('error');
        serverConnected = false;
        const probeBefore = probeCount;
        es.emit('open');
        await Promise.resolve();
        await Promise.resolve();
        expect(probeCount).toBe(probeBefore + 1);

        // Unsubscribe clears connected status and statusSeq so a restarted server epoch is accepted
        es.emit('status', status(true, 20));
        expect(tracker.getStatus().connected).toBe(true);
        tracker.unsubscribe();
        expect(tracker.getStatus().connected).toBe(false);
        expect(tracker.step(createDefaultTrackingConfig()).telemetry.active).toBe(false);

        tracker.subscribe({});
        const es2 = MockES.instances[MockES.instances.length - 1];
        es2.emit('status', status(true, 1));
        expect(tracker.getStatus().connected).toBe(true);
      }
    );
  });

  it('keeps statusSeq across transient CONNECTING errors and resets it only on CLOSED errors', async () => {
    await withBrowser(
      () =>
        Promise.resolve(
          new Response(JSON.stringify(status(false, 10)), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        ),
      async () => {
        const tracker = new IPhoneVtsTracker();
        tracker.subscribe({});
        const es = MockES.instances[0];

        es.emit('status', status(false, 10));
        expect(tracker.getStatus().connected).toBe(false);

        // Transient CONNECTING (readyState=0) error must keep statusSeq so stale connected events are dropped
        es.readyState = 0;
        es.emit('error');
        es.emit('status', status(true, 9));
        expect(tracker.getStatus().connected).toBe(false);

        // Permanent CLOSED (readyState=2) error clears statusSeq so a new server epoch is accepted
        es.readyState = 2;
        es.emit('error');
        expect(tracker.isBridgeAvailable()).toBe(false);
        es.emit('status', status(true, 1));
        expect(tracker.getStatus().connected).toBe(true);
      }
    );
  });

  it('ignores connected probeBridge during disconnect, resets live packet on disconnect response, and ignores connectPhone after unsubscribe', async () => {
    const disconnectDeferred = new Deferred<Response>();
    const connectDeferred = new Deferred<Response>();
    let probeConnected = true;

    await withBrowser(
      (url) => {
        const u = String(url);
        if (u.includes('/status')) {
          return Promise.resolve(
            new Response(JSON.stringify(status(probeConnected, 12)), {
              status: 200,
              headers: { 'content-type': 'application/json' },
            })
          );
        }
        if (u.includes('/disconnect')) {
          return disconnectDeferred.promise;
        }
        if (u.includes('/connect')) {
          return connectDeferred.promise;
        }
        return Promise.reject(new Error(`unexpected url: ${u}`));
      },
      async () => {
        const tracker = new IPhoneVtsTracker();
        tracker.subscribe({});
        const es = MockES.instances[0];
        es.emit('status', status(true, 5));

        const disconnectPromise = tracker.disconnectPhone();
        // probeBridge returning connected=true while disconnect is still in flight must be ignored
        probeConnected = true;
        const probeResult = await tracker.probeBridge();
        expect(probeResult?.connected).toBe(false);
        expect(tracker.getStatus().connected).toBe(false);

        // Inject a lingering packet directly to verify disconnect response clears live state
        const raw = tracker as unknown as Record<string, unknown>;
        raw.latestPacket = {
          timestamp: Date.now(),
          hotkey: -1,
          faceFound: true,
          rotation: { x: 10, y: 0, z: 0 },
          position: { x: 0, y: 0, z: 0 },
          eyeLeft: { x: 0, y: 0, z: 0 },
          eyeRight: { x: 0, y: 0, z: 0 },
          blendShapes: {},
        };
        raw.lastPacketMs = performance.now();

        disconnectDeferred.resolve(
          new Response(JSON.stringify({ ok: true, status: status(false, 13) }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        );
        await disconnectPromise;
        expect(tracker.getStatus().connected).toBe(false);
        expect(raw.latestPacket).toBeNull();
        expect(tracker.step(createDefaultTrackingConfig()).params).toBeNull();

        // In-flight connectPhone resolving after unsubscribe must not re-mark connected=true
        const connectPromise = tracker.connectPhone('192.168.1.5', 21412);
        tracker.unsubscribe();
        connectDeferred.resolve(
          new Response(JSON.stringify({ ok: true, status: status(true, 14) }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        );
        const connectResult = await connectPromise;
        expect(connectResult.connected).toBe(false);
        expect(tracker.getStatus().connected).toBe(false);
      }
    );
  });

  it('clamps telemetry blinks and ignores NaN config.smoothing', () => {
    const tracker = new IPhoneVtsTracker();
    const raw = tracker as unknown as Record<string, unknown>;
    raw.status = { ...tracker.getStatus(), connected: true, receiving: true };
    raw.lastPacketMs = performance.now();
    raw.latestPacket = {
      timestamp: Date.now(),
      hotkey: -1,
      faceFound: true,
      rotation: { x: 10, y: 0, z: 0 },
      position: { x: 0, y: 0, z: 0 },
      eyeLeft: { x: 0, y: 0, z: 0 },
      eyeRight: { x: 0, y: 0, z: 0 },
      blendShapes: { eyeBlinkLeft: 2.5, eyeBlinkRight: Number.NaN },
    };
    const res = tracker.step({ ...createDefaultTrackingConfig(), smoothing: Number.NaN });
    expect(Number.isFinite(res.params?.ParamAngleX)).toBe(true);
    expect(res.telemetry.eyeBlinkL).toBe(0);
    expect(res.telemetry.eyeBlinkR).toBe(1);
  });
});

describe('DeviceGyroTracker hardening', () => {
  it('stays continuous across beta = 90 deg, survives NaN dt, guards reentrant stop, and pauses watchdog when hidden', async () => {
    expect(Number.isFinite(projectAccelToScreen(1, 2, Number.NaN).x)).toBe(true);
    const verticalFlipA = computeGravityTiltFromAccel(0.01, 9.81, -0.01)!;
    const verticalFlipB = computeGravityTiltFromAccel(0.01, 9.81, 0.01)!;
    expect(Math.abs(verticalFlipA.rollDeg - verticalFlipB.rollDeg)).toBeLessThan(1);

    const prevWin = globalThis.window;
    const prevDoc = globalThis.document;
    const winListeners = new Map<string, (ev: unknown) => void>();
    const docListeners = new Map<string, () => void>();
    const mockDoc = {
      hidden: true,
      addEventListener: (t: string, fn: () => void) => docListeners.set(t, fn),
      removeEventListener: (t: string) => docListeners.delete(t),
    };
    let timeoutCalls = 0;
    globalThis.document = mockDoc as unknown as Document;
    globalThis.window = {
      isSecureContext: true,
      screen: { orientation: { angle: 0 } },
      DeviceOrientationEvent: {},
      DeviceMotionEvent: {},
      addEventListener: (t: string, fn: (ev: unknown) => void) => winListeners.set(t, fn),
      removeEventListener: (t: string) => winListeners.delete(t),
      setTimeout: (fn: () => void, ms: number) => {
        timeoutCalls += 1;
        return globalThis.setTimeout(fn, ms);
      },
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
    } as unknown as Window & typeof globalThis;

    try {
      const tracker = new DeviceGyroTracker();
      const onUnavailable = vi.fn();
      await tracker.start({ onUnavailable, timeoutMs: 25 });
      expect(timeoutCalls).toBe(0);

      // Visible transition arms watchdog; stop via onFirstReading prevents origin leak
      mockDoc.hidden = false;
      docListeners.get('visibilitychange')?.();
      expect(timeoutCalls).toBe(1);
      tracker.stop();
      expect(docListeners.size).toBe(0);

      await tracker.start({
        timeoutMs: 5000,
        onFirstReading: () => {
          tracker.stop();
        },
      });
      const onOrient = winListeners.get('deviceorientation')!;
      onOrient({ beta: 45, gamma: 20 });
      expect(tracker.isRunning()).toBe(false);
      expect(tracker.step(0.05).params.ParamAngleX).toBe(0);

      // Normal session: beta crossing 90 deg does not flip targetRoll, and NaN dt does not poison
      await tracker.start({ timeoutMs: 5000 });
      const onOrient2 = winListeners.get('deviceorientation')!;
      onOrient2({ beta: 89, gamma: 89 });
      onOrient2({ beta: 91, gamma: -89 });
      const afterCross = tracker.step(0.05);
      expect(Math.abs(afterCross.params.ParamAngleX)).toBeLessThan(1);
      expect(Number.isFinite(tracker.step(Number.NaN).params.ParamAngleX)).toBe(true);
      expect(Number.isFinite(tracker.step(0.016).params.ParamAngleX)).toBe(true);
      tracker.stop();

      // Side-edge landscape upright (gamma = ±90) matches polarity of adjacent face-up angles (±89.9)
      for (const [originGamma, nearGamma, movedGamma] of [
        [90, 89.9, 80],
        [-90, -89.9, -80],
      ] as const) {
        const runPair = async (g0: number, g1: number) => {
          await tracker.start({ timeoutMs: 5000 });
          const cb = winListeners.get('deviceorientation')!;
          cb({ beta: 0, gamma: g0 });
          cb({ beta: 0, gamma: g1 });
          const out = tracker.step(0.05).params.ParamAngleX;
          tracker.stop();
          return out;
        };
        const exact = await runPair(originGamma, movedGamma);
        const adjacent = await runPair(nearGamma, movedGamma);
        expect(Math.sign(exact)).toBe(Math.sign(adjacent));
        expect(Math.abs(exact - adjacent)).toBeLessThan(0.5);
      }

      // Calling calibrateNeutral() inside onFirstReading locks onto the first reading (not 0, 0)
      await tracker.start({
        timeoutMs: 5000,
        onFirstReading: () => {
          tracker.calibrateNeutral();
        },
      });
      const onOrient3 = winListeners.get('deviceorientation')!;
      onOrient3({ beta: 45, gamma: 20 });
      expect(tracker.step(0.05).params.ParamAngleX).toBe(0);
      onOrient3({ beta: 0, gamma: 0 });
      expect(Math.abs(tracker.step(0.05).params.ParamAngleX)).toBeGreaterThan(1);
      tracker.stop();
    } finally {
      globalThis.window = prevWin;
      globalThis.document = prevDoc;
    }
  });
});

describe('DSP, physics, viseme, eye compensation, motions, and pacer finite guards', () => {
  it('guards OneEuroFilter, Live2DPhysicsEngine, viseme, petFaceCompensation, ModelMotionPlayer, and pacer', () => {
    const f = new OneEuroFilter(1.6, 0.06);
    expect(f.filter(1, 1 / 60)).toBe(1);
    f.setParams(Number.NaN, Number.NaN);
    expect(f.filter(Number.NaN, 1 / 60)).toBe(1);
    expect(Number.isFinite(f.filter(2, 1 / 60))).toBe(true);

    const engine = new Live2DPhysicsEngine();
    const rig = makeRig('PhysTest');
    engine.setChains(rig.physics, Number.POSITIVE_INFINITY);
    const params = createDefaultParams();
    params.ParamCatEarGlow = Number.NaN;
    const out = engine.update(
      Number.NaN,
      params,
      {
        enabled: true,
        hairStiffness: 30,
        hairDamping: 0.9,
        eyeJellyIntensity: 1,
        clothIntensity: 1,
        earBounce: 1,
        bustIntensity: 1,
        bustSoftness: 1,
        breathEnabled: true,
        breathSpeed: Number.NaN,
        breathAmp: Number.NaN,
        autoBlink: false,
        blinkInterval: 3.5,
        ledPulse: true,
      },
      false
    );
    expect(Number.isFinite(out.ParamBreath)).toBe(true);
    expect(Number.isFinite(out.ParamCatEarGlow)).toBe(true);
    for (let i = 0; i < 60; i++) {
      const stepOut = engine.update(
        1 / 30,
        { ...createDefaultParams(), ParamAngleY: i % 2 === 0 ? 20 : -20 },
        {
          enabled: true,
          hairStiffness: 30,
          hairDamping: 0.5,
          eyeJellyIntensity: 1,
          clothIntensity: 1,
          earBounce: 1,
          bustIntensity: 1,
          bustSoftness: 1,
          breathEnabled: false,
          breathSpeed: 1,
          breathAmp: 1,
          autoBlink: false,
          blinkInterval: 3.5,
          ledPulse: false,
        },
        false
      );
      expect(Number.isFinite(stepOut.ParamCatEarBounce)).toBe(true);
      expect(Math.abs(stepOut.ParamCatEarBounce)).toBeLessThanOrEqual(1.35);
    }

    const tl = buildVisemeTimelineSync('hello', Number.NaN);
    expect(Number.isFinite(tl.totalMs)).toBe(true);
    expect(tl.totalMs).toBeGreaterThan(0);

    const eye = computeEyeAndGazeParams({
      blinkL: Number.NaN,
      blinkR: 0.2,
      wideL: 0,
      wideR: 0,
      lookOutL: Number.NaN,
      lookInL: 0,
      lookOutR: 0,
      lookInR: 0,
      lookUp: 0,
      lookDown: 0,
      eyeSensitivity: Number.NaN,
      mirror: true,
      petMode: true,
    });
    expect(Number.isFinite(eye.eyeLOpen)).toBe(true);
    expect(Number.isFinite(eye.gazeX)).toBe(true);

    const [motion] = parseModelMotions({
      motions: [
        {
          id: 'idle1',
          name: 'Idle',
          kind: 'idle',
          durationSec: 1,
          keyframes: [{ params: { ParamAngleX: 0 } }, { params: { ParamAngleX: 10 } }],
        },
      ],
    });
    const player = new ModelMotionPlayer();
    player.setIdle([motion]);
    const working = createDefaultParams();
    player.sample(working, 0.1, true);
    const snap = working.ParamAngleX;
    const workingBad = createDefaultParams();
    player.sample(workingBad, Number.NaN, true);
    player.sample(workingBad, -0.5, true);
    expect(Number.isFinite(workingBad.ParamAngleX)).toBe(true);
    expect(snap).toBeGreaterThan(0);

    const pacer = createWebcamFramePacer();
    expect(shouldPaceWebcamFrame(pacer, 10, 30)).toBe(true);
    expect(shouldPaceWebcamFrame(pacer, Number.NaN, 30)).toBe(false);
    expect(Number.isFinite(pacer.lastAtMs)).toBe(true);
  });
});
