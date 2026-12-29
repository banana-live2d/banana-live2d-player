import assert from 'node:assert/strict';
import { it as test } from 'vitest';
import {
  AudioLipSyncAnalyzer,
  applyAudioLipSyncToParams,
  createAudioLipSyncFrame,
  createLiveFormantCues,
  createLiveFormantTracker,
  extractLiveFormantCuesInto,
} from '../src/engine/audioLipSync.ts';
import { createMic } from './helpers/fakeMic.ts';

// Deterministic synthetic spectra and mic windows.
const SHAPES = {
  a: {
    floor: -78,
    peaks: [
      [800, 34, 220],
      [1250, 26, 260],
    ],
  },
  i: {
    floor: -80,
    peaks: [
      [300, 30, 120],
      [2500, 30, 420],
    ],
  },
  u: {
    floor: -82,
    peaks: [
      [320, 36, 140],
      [780, 18, 200],
    ],
  },
  s: { floor: -84, peaks: [[6200, 28, 1800]] },
  quiet: { floor: -98, peaks: [[700, 14, 300]] },
};

function makeSpectrum(bins, sampleRate, shape, seed) {
  let s = seed >>> 0;
  const rnd = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296;
  const { floor, peaks } = SHAPES[shape];
  const out = new Float32Array(bins);
  const hzPerBin = (sampleRate * 0.5) / bins;
  for (let i = 0; i < bins; i++) {
    const hz = i * hzPerBin;
    let db = floor + (rnd() - 0.5) * 6;
    for (const [f, gain, bw] of peaks) db += gain * Math.exp(-(((hz - f) / bw) ** 2));
    out[i] = db;
  }
  return out;
}

/** A 140 Hz voice with one overtone, on a small constant offset. */
const voice = (amp) => (t) =>
  0.03 + amp * (Math.sin(2 * Math.PI * 140 * t) + 0.3 * Math.sin(2 * Math.PI * 420 * t));

// 50-frame mic script: rising speech across vowels, a sibilant, a quiet tail, then a suspended
// context (decay path), then running again.
const MIC_SCRIPT = Array.from({ length: 50 }, (_, k) => ({
  shape: ['a', 'i', 'u', 'a', 's', 'u', 'i', 'quiet'][k % 8],
  amp: k < 18 ? 0.05 + 0.4 * Math.abs(Math.sin(k * 0.45)) : k < 22 ? 0.004 : 0.3,
  state: k >= 22 && k < 47 ? 'suspended' : 'running',
  dtSec: 1 / 60,
}));

/** Fills a spectrum the way an AnalyserNode does: smoothed once per read, on linear magnitudes. */
function smoothedSpectrum(currentFrame) {
  const magnitudes = new Float32Array(512);
  return function fill(bins) {
    const frame = currentFrame();
    const fresh = makeSpectrum(bins.length, 48000, MIC_SCRIPT[frame].shape, frame);
    const keep = this.smoothingTimeConstant;
    for (const i of bins.keys()) {
      magnitudes[i] = keep * magnitudes[i] + (1 - keep) * 10 ** (fresh[i] / 20);
      bins[i] = 20 * Math.log10(magnitudes[i]);
    }
  };
}

test('extractLiveFormantCuesInto overwrites stale output and stays silent without a spectrum', () => {
  const out = createLiveFormantCues();
  for (const [bins, sampleRate] of [
    [512, 48000],
    [1024, 44100],
  ]) {
    for (const shape of ['a', 'i', 'u', 's', 'quiet']) {
      Object.assign(out, { sibilance: NaN, formBias: NaN, roundBias: NaN, confidence: NaN });
      const spectrum = makeSpectrum(bins, sampleRate, shape, bins + shape.charCodeAt(0));
      const result = extractLiveFormantCuesInto(
        out,
        spectrum,
        sampleRate,
        createLiveFormantTracker(),
        16667
      );
      assert.equal(result, out);
      for (const v of Object.values(out))
        assert.ok(Number.isFinite(v), `${bins}/${shape}: ${JSON.stringify(out)}`);
    }
  }
  for (const [freqDb, sampleRate] of [
    [new Float32Array(0), 48000],
    [makeSpectrum(512, 48000, 'a', 1), 0],
  ]) {
    Object.assign(out, { sibilance: 1, formBias: 1, roundBias: 1, confidence: 1 });
    extractLiveFormantCuesInto(out, freqDb, sampleRate, createLiveFormantTracker(), 16667);
    assert.deepEqual(out, { sibilance: 0, formBias: 0, roundBias: 0, confidence: 0 });
  }
});

/** Lets `sample` read every frame of the script from a newly started analyzer. */
async function runMicScript(sample) {
  let frame = 0;
  const mic = createMic({ spectrum: smoothedSpectrum(() => frame) });
  const analyzer = new AudioLipSyncAnalyzer(mic.wiring);
  await analyzer.start();
  const samples = [];
  for (const { amp, state, dtSec } of MIC_SCRIPT) {
    mic.time = frame / 60;
    mic.hears = voice(amp);
    mic.contextState = state;
    samples.push(sample(analyzer, { dtSec, smoothing: 0.35, sensitivity: 1.2 }));
    frame += 1;
  }
  analyzer.stop();
  return samples;
}

test('getMouthStateInto clears the frame it is given while the microphone is off', () => {
  const frame = { open: 1, form: 1, funnel: 1, pucker: 1, activity: 1 };
  const analyzer = new AudioLipSyncAnalyzer(createMic().wiring);
  assert.equal(analyzer.getMouthStateInto(frame, { dtSec: 1 / 60 }), frame);
  assert.deepEqual(frame, createAudioLipSyncFrame());
});

test('getMouthStateInto gives the same frames in one reused object as in new ones', async () => {
  const shared = createAudioLipSyncFrame();
  const reused = await runMicScript((analyzer, options) =>
    structuredClone(analyzer.getMouthStateInto(shared, options))
  );
  const separate = await runMicScript((analyzer, options) =>
    analyzer.getMouthStateInto(createAudioLipSyncFrame(), options)
  );
  assert.deepEqual(reused, separate);

  // The script does speak, and a suspended context closes the mouth.
  assert.ok(reused.some(({ open, activity }) => open > 0.3 && activity === 1));
  assert.ok(reused.some(({ form, funnel }) => form !== 0 && funnel !== 0));
  const suspended = reused.filter((_, i) => MIC_SCRIPT[i].state === 'suspended');
  assert.deepEqual(new Set(suspended.slice(-2).map(({ open }) => open)), new Set([0]));
});

test('getMouthOpen follows the same envelope as getMouthStateInto', async () => {
  const frames = await runMicScript(
    (a, options) => a.getMouthStateInto(createAudioLipSyncFrame(), options).open
  );
  const opens = await runMicScript((a, options) => a.getMouthOpen(options));
  assert.deepEqual(opens, frames);
});

function mouthParams(overrides = {}) {
  return {
    ParamMouthOpenY: 0.2,
    ParamMouthForm: 0.2,
    ParamMouthFunnel: 0.3,
    ParamMouthPucker: 0.1,
    ParamAngleX: 7,
    ...overrides,
  };
}

const near = (actual, expected) =>
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);

test('applyAudioLipSyncToParams leaves params untouched for a silent frame', () => {
  const working = mouthParams();
  applyAudioLipSyncToParams(working, { open: 0, form: 0.9, funnel: 0.9, pucker: 0.9, activity: 0 });
  assert.deepEqual(working, mouthParams());
});

test('applyAudioLipSyncToParams only raises mouth opening while voice activity is below the vowel gate', () => {
  const working = mouthParams();
  applyAudioLipSyncToParams(working, {
    open: 0.6,
    form: -0.5,
    funnel: 0.7,
    pucker: 0.7,
    activity: 0.01,
  });
  assert.deepEqual(working, mouthParams({ ParamMouthOpenY: 0.6 }));

  const wide = mouthParams({ ParamMouthOpenY: 0.8 });
  applyAudioLipSyncToParams(wide, { open: 0.6, form: 0, funnel: 0, pucker: 0, activity: 0 });
  assert.equal(wide.ParamMouthOpenY, 0.8);
});

test('applyAudioLipSyncToParams merges vowel form by activity and keeps the stronger funnel/pucker', () => {
  const working = mouthParams();
  applyAudioLipSyncToParams(working, {
    open: 0.5,
    form: 0.5,
    funnel: 0.1,
    pucker: 0.4,
    activity: 1,
  });
  assert.equal(working.ParamMouthOpenY, 0.5);
  near(working.ParamMouthForm, 0.2 + (0.5 - 0.2 * 0.32) * 0.82);
  assert.equal(working.ParamMouthFunnel, 0.3);
  assert.equal(working.ParamMouthPucker, 0.4);
  assert.equal(working.ParamAngleX, 7);

  const half = mouthParams({ ParamMouthForm: 0 });
  applyAudioLipSyncToParams(half, { open: 0.5, form: -0.4, funnel: 0, pucker: 0, activity: 0.5 });
  near(half.ParamMouthForm, -0.4 * 0.41);
});

test('applyAudioLipSyncToParams clamps merged mouth form to [-1, 1]', () => {
  const high = mouthParams({ ParamMouthForm: 0.9 });
  applyAudioLipSyncToParams(high, { open: 0.5, form: 1, funnel: 0, pucker: 0, activity: 1 });
  assert.equal(high.ParamMouthForm, 1);

  const low = mouthParams({ ParamMouthForm: -0.9 });
  applyAudioLipSyncToParams(low, { open: 0.5, form: -1, funnel: 0, pucker: 0, activity: 1 });
  assert.equal(low.ParamMouthForm, -1);
});
