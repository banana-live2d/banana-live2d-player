/**
 * Cloud TTS / real audio waveform-driven lip-sync analysis engine (pure WebAudio DSP)
 *
 * 1. Whole-waveform analysis before playback (AudioBuffer → 10ms frame envelope + zero-crossing rate + adaptive noise gate + speech-island VAD)
 * 2. Text phoneme timeline → precise alignment to real speech islands (leading / mid-sentence breath / trailing silence keep the mouth 100% closed, no drift)
 * 3. Real-time FFT formant extraction for any fftSize (detects sibilants s/sh/x/f and low / mid / high vowel tendencies)
 */

import type { ParamValues } from '../types/live2d.ts';
import type { VisemeSegment, VisemeTimeline } from './viseme.ts';

export interface SpeechIsland {
  startMs: number;
  endMs: number;
  peak: number;
}

export interface AudioLipAnalysis {
  durationMs: number;
  hopMs: number;
  /** Normalized loudness envelope [0..1] (exactly 0 in silence) */
  energy: Float32Array;
  /** Sibilant / breath ratio [0..1] (high for voiceless fricatives like s/sh/x/f; auto-reduces jaw opening) */
  sibilant: Float32Array;
  /** Voiced flag after hysteresis smoothing (0/1) */
  voiced: Uint8Array;
  /** Real voiced spans (speech islands); very short plosive gaps merged, real breath pauses kept */
  islands: SpeechIsland[];
}

export interface AudioFrameSample {
  energy: number;
  sibilant: number;
  voiced: boolean;
}

export interface LiveFormantCues {
  /** Voiceless fricative strength [0..1] */
  sibilance: number;
  /** Mouth-corner spread / round tendency [-1..1] (positive toward I/E, negative toward O/U) */
  formBias: number;
  /** Rounding tendency [0..1] (toward O/U) */
  roundBias: number;
  /** Spectral confidence [0..1] */
  confidence: number;
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo <= 0 && hi >= 0 ? 0 : lo;
  return Math.max(lo, Math.min(hi, v));
}

function percentile(values: Float32Array, p: number): number {
  if (values.length === 0) return 0;
  const sorted = Float32Array.from(values).sort();
  const idx = clamp(Math.floor(p * (sorted.length - 1)), 0, sorted.length - 1);
  return sorted[idx];
}

/**
 * Scans the whole decoded audio once before playback (usually <2ms): 10ms loudness envelope,
 * sibilant features and real voiced spans.
 */
export function analyzeAudioBuffer(buffer: AudioBuffer, hopMs = 10): AudioLipAnalysis {
  const safeHopMs = Number.isFinite(hopMs) && hopMs > 0 ? hopMs : 10;
  const sr = buffer.sampleRate;
  const len = buffer.length;
  const chCount = buffer.numberOfChannels;
  if (!Number.isFinite(sr) || sr <= 0 || len <= 0 || chCount <= 0) {
    return {
      durationMs: 0,
      hopMs: safeHopMs,
      energy: new Float32Array(0),
      sibilant: new Float32Array(0),
      voiced: new Uint8Array(0),
      islands: [],
    };
  }
  const durationMs = (len / sr) * 1000;

  // Mono downmix
  const mono = new Float32Array(len);
  for (let c = 0; c < chCount; c++) {
    const ch = buffer.getChannelData(c);
    const gain = 1 / chCount;
    for (let i = 0; i < len; i++) {
      const sample = ch[i];
      if (Number.isFinite(sample)) {
        mono[i] += sample * gain;
      }
    }
  }

  const hopSamples = Math.max(1, Math.round((sr * safeHopMs) / 1000));
  const winSamples = Math.max(hopSamples, Math.round((sr * 25) / 1000));
  const frameCount = Math.max(1, Math.ceil(len / hopSamples));

  const rawRms = new Float32Array(frameCount);
  const rawZcr = new Float32Array(frameCount);

  for (let f = 0; f < frameCount; f++) {
    const center = f * hopSamples;
    const start = Math.max(0, center - (winSamples >> 1));
    const end = Math.min(len, start + winSamples);
    const count = Math.max(1, end - start);

    let sumSq = 0;
    let crossings = 0;
    let prev = mono[start];
    for (let i = start; i < end; i++) {
      const s = mono[i];
      sumSq += s * s;
      if ((s >= 0 && prev < 0) || (s < 0 && prev >= 0)) crossings++;
      prev = s;
    }
    rawRms[f] = Math.sqrt(sumSq / count);
    // Convert zero-crossing rate to an approximate frequency (Hz)
    rawZcr[f] = (crossings / count) * (sr * 0.5);
  }

  // Adaptive noise floor and peak calibration (handles quiet / loud cloud voices
  // as well as compact, tightly trimmed utterances with little or no silent padding).
  const ABS_NOISE_FLOOR = 0.004;
  // Above ~-32 dBFS, a sustained low-percentile frame is voiced speech rather than ambient noise.
  const MAX_AMBIENT_NOISE_RMS = 0.025;
  const p05 = percentile(rawRms, 0.05);
  const p94 = percentile(rawRms, 0.94);

  let noiseFloor = ABS_NOISE_FLOOR;
  if (p94 <= MAX_AMBIENT_NOISE_RMS) {
    noiseFloor = Math.max(ABS_NOISE_FLOOR, p05 * 1.45);
  } else if (p05 <= MAX_AMBIENT_NOISE_RMS && p05 <= p94 * 0.25) {
    // Low percentile sits within ambient-noise range and >=12 dB below speech peak.
    noiseFloor = Math.max(ABS_NOISE_FLOOR, p05 * 1.45);
  }
  const peakCeil = Math.max(noiseFloor + 0.04, p94);
  const dynSpan = Math.max(0.03, peakCeil - noiseFloor);

  const energy = new Float32Array(frameCount);
  const sibilant = new Float32Array(frameCount);

  for (let f = 0; f < frameCount; f++) {
    const norm = clamp((rawRms[f] - noiseFloor) / dynSpan, 0, 1);
    // Soft-knee compression: quiet syllables still move clearly, silence stays exactly 0
    energy[f] = norm > 0.015 ? Math.pow(norm, 0.76) : 0;
    // ZCR above ~2800Hz with low-to-mid energy is usually an s/sh/x/f sibilant
    const sibScore = clamp((rawZcr[f] - 2600) / 3200, 0, 1);
    sibilant[f] = energy[f] > 0.04 ? sibScore : 0;
  }

  // Light 3-point smoothing to remove single-frame spikes
  const smoothEnergy = new Float32Array(frameCount);
  for (let f = 0; f < frameCount; f++) {
    const prev = f > 0 ? energy[f - 1] : energy[f];
    const next = f + 1 < frameCount ? energy[f + 1] : energy[f];
    smoothEnergy[f] = prev * 0.22 + energy[f] * 0.56 + next * 0.22;
  }

  // Hysteresis VAD (two thresholds avoid flicker at the boundary)
  const voiced = new Uint8Array(frameCount);
  let active = false;
  for (let f = 0; f < frameCount; f++) {
    const e = smoothEnergy[f];
    if (!active && e >= 0.11) active = true;
    else if (active && e < 0.05) active = false;
    voiced[f] = active ? 1 : 0;
  }

  // Bridge in-sentence plosive / phoneme gaps shorter than 95ms; keep real punctuation / breath pauses >= 95ms
  const maxBridgeFrames = Math.round(95 / safeHopMs);
  let gapStart = -1;
  for (let f = 0; f < frameCount; f++) {
    if (voiced[f] === 0) {
      if (gapStart < 0) gapStart = f;
    } else {
      if (gapStart > 0 && f - gapStart <= maxBridgeFrames) {
        for (let k = gapStart; k < f; k++) voiced[k] = 1;
      }
      gapStart = -1;
    }
  }

  // Drop very short noise clicks (< 40ms) and collect speech islands
  const minIslandFrames = Math.max(2, Math.round(40 / safeHopMs));
  const islands: SpeechIsland[] = [];
  let runStart = -1;
  for (let f = 0; f <= frameCount; f++) {
    const v = f < frameCount ? voiced[f] : 0;
    if (v === 1 && runStart < 0) {
      runStart = f;
    } else if (v === 0 && runStart >= 0) {
      const lenF = f - runStart;
      if (lenF >= minIslandFrames) {
        let peak = 0;
        for (let k = runStart; k < f; k++) {
          if (smoothEnergy[k] > peak) peak = smoothEnergy[k];
        }
        islands.push({
          startMs: runStart * safeHopMs,
          endMs: Math.min(durationMs, f * safeHopMs),
          peak,
        });
      } else {
        for (let k = runStart; k < f; k++) voiced[k] = 0;
      }
      runStart = -1;
    }
  }

  return {
    durationMs,
    hopMs: safeHopMs,
    energy: smoothEnergy,
    sibilant,
    voiced,
    islands,
  };
}

/**
 * Returns true when pre-scanned audio contains sustained audible energy (excluding silence or a stray click).
 * Used to decide whether a zero-island analysis should fall back to a scaled viseme timeline
 * rather than locking the mouth closed.
 */
export function hasAudibleEnergy(analysis: AudioLipAnalysis, minEnergy = 0.045): boolean {
  const n = analysis.energy.length;
  if (n === 0) return false;
  let activeFrames = 0;
  let run = 0;
  let maxRun = 0;
  for (let i = 0; i < n; i++) {
    if (analysis.energy[i] >= minEnergy) {
      activeFrames++;
      run++;
      if (run > maxRun) maxRun = run;
    } else {
      run = 0;
    }
  }
  const hopMs = Number.isFinite(analysis.hopMs) && analysis.hopMs > 0 ? analysis.hopMs : 10;
  const minFrames = Math.min(n, Math.max(1, Math.round(40 / hopMs)));
  return maxRun >= minFrames && activeFrames / n >= 0.05;
}

/** Linearly samples the pre-analysed envelope at a given millisecond (supports lookahead). */
export function sampleAudioFrame(analysis: AudioLipAnalysis, ms: number): AudioFrameSample {
  const n = analysis.energy.length;
  if (
    n === 0 ||
    !Number.isFinite(ms) ||
    !Number.isFinite(analysis.durationMs) ||
    !Number.isFinite(analysis.hopMs) ||
    analysis.hopMs <= 0 ||
    ms < 0 ||
    ms > analysis.durationMs
  ) {
    return { energy: 0, sibilant: 0, voiced: false };
  }
  const f = ms / analysis.hopMs;
  const i0 = clamp(Math.floor(f), 0, n - 1);
  const i1 = clamp(i0 + 1, 0, n - 1);
  const frac = f - i0;
  return {
    energy: analysis.energy[i0] * (1 - frac) + analysis.energy[i1] * frac,
    sibilant: analysis.sibilant[i0] * (1 - frac) + analysis.sibilant[i1] * frac,
    voiced: analysis.voiced[i0] === 1 || analysis.voiced[i1] === 1,
  };
}

/**
 * Aligns the text-derived viseme timeline to the real speech islands (VAD):
 * - Leading silence, mid-sentence breaths and trailing silence are strictly REST (never open the mouth without sound)
 * - When the clause count matches the island count, map them one-to-one onto the real start/end times
 * - Otherwise map proportionally by total voiced time and skip every real pause
 */
export function alignTimelineToAudio(
  base: VisemeTimeline,
  analysis: AudioLipAnalysis
): VisemeTimeline {
  const totalMs = analysis.durationMs;
  const islands = analysis.islands;
  if (base.segments.length === 0 || islands.length === 0 || totalMs <= 0) {
    return base;
  }

  // Split the text timeline into clauses at long pauses (REST >= 110ms, i.e. commas / periods / newlines)
  const clauses: VisemeSegment[][] = [];
  let cur: VisemeSegment[] = [];
  for (const seg of base.segments) {
    if (seg.viseme === 'REST' && seg.durMs >= 110) {
      if (cur.length > 0) {
        clauses.push(cur);
        cur = [];
      }
    } else {
      cur.push(seg);
    }
  }
  if (cur.length > 0) clauses.push(cur);

  // Trim extra leading and trailing REST from each clause
  const trimmedClauses = clauses
    .map((cl) => {
      let s = 0;
      let e = cl.length;
      while (s < e && cl[s].viseme === 'REST') s++;
      while (e > s && cl[e - 1].viseme === 'REST') e--;
      return cl.slice(s, e);
    })
    .filter((cl) => cl.length > 0);

  if (trimmedClauses.length === 0) return base;

  const out: VisemeSegment[] = [];
  let cursorMs = 0;

  const pushSeg = (
    viseme: VisemeSegment['viseme'],
    startMs: number,
    durMs: number,
    charIndex: number
  ) => {
    if (durMs <= 0.5) return;
    const prev = out[out.length - 1];
    if (prev && prev.viseme === viseme && Math.abs(prev.startMs + prev.durMs - startMs) < 1) {
      prev.durMs += durMs;
    } else {
      out.push({ viseme, startMs, durMs, charIndex });
    }
  };

  if (trimmedClauses.length === islands.length) {
    // Exact clause ↔ speech island 1:1 mapping
    for (let k = 0; k < islands.length; k++) {
      const isl = islands[k];
      const cl = trimmedClauses[k];
      if (isl.startMs > cursorMs + 1) {
        pushSeg('REST', cursorMs, isl.startMs - cursorMs, cl[0].charIndex);
      }
      const clDur = cl.reduce((acc, s) => acc + s.durMs, 0);
      const islDur = Math.max(10, isl.endMs - isl.startMs);
      const scale = clDur > 0 ? islDur / clDur : 1;
      let t = isl.startMs;
      for (const s of cl) {
        const d = s.durMs * scale;
        pushSeg(s.viseme, t, d, s.charIndex);
        t += d;
      }
      cursorMs = isl.endMs;
    }
  } else {
    // Clause and pause counts differ: map every viseme into the real speech islands by cumulative voiced time, strictly skipping silent gaps
    const flatSpeech: VisemeSegment[] = [];
    for (const cl of trimmedClauses) {
      for (const s of cl) flatSpeech.push(s);
    }
    const speechTotal = flatSpeech.reduce((acc, s) => acc + s.durMs, 0);
    const voicedTotal = islands.reduce((acc, isl) => acc + (isl.endMs - isl.startMs), 0);
    if (speechTotal <= 0 || voicedTotal <= 0) return base;

    // Precompute the cumulative voiced-time → real audio-time mapping
    const scale = voicedTotal / speechTotal;
    let islIdx = 0;
    let islOffset = 0; // Milliseconds already consumed in the current island

    // Leading silence
    if (islands[0].startMs > 1) {
      pushSeg('REST', 0, islands[0].startMs, flatSpeech[0].charIndex);
      cursorMs = islands[0].startMs;
    }

    for (const seg of flatSpeech) {
      let rem = seg.durMs * scale;
      while (rem > 0.5 && islIdx < islands.length) {
        const isl = islands[islIdx];
        const islLen = isl.endMs - isl.startMs;
        const avail = islLen - islOffset;
        if (avail <= 0.5) {
          const prevEnd = isl.endMs;
          islIdx++;
          islOffset = 0;
          if (islIdx < islands.length) {
            const nextStart = islands[islIdx].startMs;
            if (nextStart > prevEnd + 1) {
              pushSeg('REST', prevEnd, nextStart - prevEnd, seg.charIndex);
            }
            cursorMs = nextStart;
          }
          continue;
        }
        const take = Math.min(rem, avail);
        const startAt = isl.startMs + islOffset;
        pushSeg(seg.viseme, startAt, take, seg.charIndex);
        islOffset += take;
        cursorMs = startAt + take;
        rem -= take;
      }
    }
  }

  // Trailing silence
  if (totalMs > cursorMs + 1) {
    const lastChar = out.length > 0 ? out[out.length - 1].charIndex : 0;
    pushSeg('REST', cursorMs, totalMs - cursorMs, lastChar);
  }

  return { segments: out, totalMs };
}

/**
 * Time constant (s) that reproduces an AnalyserNode `smoothingTimeConstant` read once per 60 Hz frame.
 * The node applies that factor on every read, so its smoothing speeds up at higher frame rates.
 */
export function analyserSmoothingTauSec(smoothingTimeConstant: number): number {
  const safe = Number.isFinite(smoothingTimeConstant)
    ? Math.max(1e-6, Math.min(1 - 1e-6, smoothingTimeConstant))
    : 0.65;
  return -(1 / 60) / Math.log(safe);
}

// exp/log are cheaper than pow(10, x) / log10 in V8.
const DB_TO_MAGNITUDE = Math.LN10 / 20;

/** Number of leading bins (of `binCount`) that cover 0..`hz`. */
export function spectrumBinsThroughHz(hz: number, binCount: number, sampleRate: number): number {
  if (
    !Number.isFinite(hz) ||
    !Number.isFinite(binCount) ||
    !Number.isFinite(sampleRate) ||
    binCount <= 0 ||
    sampleRate <= 0
  ) {
    return 0;
  }
  return Math.max(0, Math.min(binCount, Math.ceil(hz / ((sampleRate * 0.5) / binCount)) + 1));
}

/**
 * AnalyserNode-style smoothing of linear bin magnitudes with a time constant instead of a per-read
 * factor. Read `freqDb` with `smoothingTimeConstant = 0`; the first `magState.length` bins are
 * overwritten with the smoothed dB spectrum (size `magState` to the bins the consumer reads).
 * `dtMicros` is the frame time in whole microseconds: an integer argument does not box a
 * HeapNumber per call the way a computed double does.
 */
export function smoothSpectrumDbInPlace(
  freqDb: Float32Array,
  magState: Float32Array,
  dtMicros: number,
  tauSec: number
): void {
  const alpha = 1 - Math.exp(-(dtMicros * 1e-6) / tauSec);
  const n = Math.min(freqDb.length, magState.length);
  for (let i = 0; i < n; i++) {
    const db = freqDb[i];
    const mag = db > -1000 ? Math.exp(db * DB_TO_MAGNITUDE) : 0;
    const s = magState[i] + (mag - magState[i]) * alpha;
    magState[i] = s;
    freqDb[i] = s > 0 ? Math.log(s) / DB_TO_MAGNITUDE : -Infinity;
  }
}

/** Allocates a zeroed cue record for `extractLiveFormantCuesInto` scratch use. */
export function createLiveFormantCues(): LiveFormantCues {
  return { sibilance: 0, formBias: 0, roundBias: 0, confidence: 0 };
}

/**
 * Slow per-voice state for `extractLiveFormantCuesInto`: running means of the two band-difference
 * features over confidently voiced frames, which absorb the speaker's spectral tilt.
 */
export interface LiveFormantTracker {
  /** Running mean of the front-F2 level minus the 450-1700 Hz level (dB), over voiced frames. */
  spreadMeanDb: number;
  /** Running mean of the F1 peak minus the 1000-1700 Hz level (dB), over voiced non-front frames. */
  roundMeanDb: number;
  /** Voiced time folded into the means so far (s); short histories adapt faster. */
  voicedSec: number;
}

// Priors for the running means before any voiced frame, between the averages of a synthetic
// five-formant voice and of macOS Japanese TTS voices.
const SPREAD_PRIOR_DB = -12;
const ROUND_PRIOR_DB = 20;
// The priors count as this much voiced time; the means then settle to a time constant of
// FORMANT_MEAN_TAU_SEC, long enough that a held vowel keeps most of its contrast for a second.
const FORMANT_PRIOR_SEC = 0.5;
const FORMANT_MEAN_TAU_SEC = 4;
// dB of feature deviation that saturates a cue.
const SPREAD_SCALE_DB = 8;
const ROUND_SCALE_DB = 8;
// Spectral flatness (dB) across the vocal bands: white noise reads about -1 dB, -6 dB/oct noise
// -2.5 to -5 dB, voiced vowels from TTS voices -6.2 dB or lower. Voicing ramps from 0 to 1.
const FLATNESS_NOISE_DB = -3.5;
const FLATNESS_VOICED_DB = -6;
// A vowel has F2 energy within this many dB of its F1 peak; hum and rumble do not.
const F2_PRESENCE_FLOOR_DB = -50;
const F2_PRESENCE_RAMP_DB = 6;
// Below this total band level the spectrum is the analyser floor: no cues at all.
const SILENT_LEVEL_DB = -100;

/** Allocates a tracker at the priors; keep one per audio source. */
export function createLiveFormantTracker(): LiveFormantTracker {
  return { spreadMeanDb: SPREAD_PRIOR_DB, roundMeanDb: ROUND_PRIOR_DB, voicedSec: 0 };
}

// Contiguous vocal band edges in Hz: F1 low (I / U), F1 high (A / E / O, and F2 of O / U),
// F2 back (A), F2 front (I / E). Then voiceless fricatives (s / sh / x / f).
const VOCAL_BAND_HZ = [200, 450, 1000, 1700, 3200] as const;
const SIBILANT_BAND_HZ = [4200, 8200] as const;
/** Highest frequency `extractLiveFormantCuesInto` reads; bins above it can stay unsmoothed. */
export const LIVE_FORMANT_MAX_HZ = SIBILANT_BAND_HZ[1];
// Mean linear power per vocal band, filled in place each call (a returned double would box per call).
const bandPowerScratch = new Float64Array(4);
const DB_TO_POWER = Math.LN10 / 10;

function writeSilentCues(out: LiveFormantCues): LiveFormantCues {
  out.sibilance = 0;
  out.formBias = 0;
  out.roundBias = 0;
  out.confidence = 0;
  return out;
}

function edgeBin(hz: number, hzPerBin: number, binCount: number): number {
  return clamp(Math.round(hz / hzPerBin), 1, binCount);
}

/**
 * Real-time vowel and fricative cues for any fftSize. Compares log band levels, so a cue does not
 * depend on loudness; subtracts the voice's running mean of each level difference, so it does not
 * depend on the speaker's spectral tilt; and gates on spectral flatness, so noise gives no vowel.
 * `dtMicros` (whole microseconds since the last frame) advances the running means. Writes into
 * `out` and returns it; allocates nothing.
 */
export function extractLiveFormantCuesInto(
  out: LiveFormantCues,
  freqDb: Float32Array,
  sampleRate: number,
  tracker: LiveFormantTracker,
  dtMicros: number
): LiveFormantCues {
  const binCount = freqDb.length;
  if (binCount === 0 || sampleRate <= 0) {
    return writeSilentCues(out);
  }
  const hzPerBin = (sampleRate * 0.5) / binCount;

  // One pass over the vocal bins: band powers plus the mean dB for the flatness measure.
  let dbSum = 0;
  let vocalBins = 0;
  let vocalPowerSum = 0;
  let lo = edgeBin(VOCAL_BAND_HZ[0], hzPerBin, binCount);
  for (let band = 0; band < 4; band++) {
    const hi = edgeBin(VOCAL_BAND_HZ[band + 1], hzPerBin, binCount);
    let sum = 0;
    for (let i = lo; i < hi; i++) {
      const rawDb = freqDb[i];
      const db = Number.isFinite(rawDb)
        ? Math.max(-200, Math.min(100, rawDb))
        : rawDb === Infinity
          ? 100
          : -200;
      dbSum += db;
      sum += Math.exp(db * DB_TO_POWER);
    }
    vocalBins += hi - lo;
    vocalPowerSum += sum;
    bandPowerScratch[band] = hi > lo ? sum / (hi - lo) : 0;
    lo = hi;
  }
  const sibLo = edgeBin(SIBILANT_BAND_HZ[0], hzPerBin, binCount);
  const sibHi = edgeBin(SIBILANT_BAND_HZ[1], hzPerBin, binCount);
  let sibSum = 0;
  for (let i = sibLo; i < sibHi; i++) {
    const rawDb = freqDb[i];
    if (rawDb > -200) {
      const db = rawDb < 100 ? rawDb : 100;
      sibSum += Math.exp(db * DB_TO_POWER);
    }
  }
  const pSib = sibHi > sibLo ? sibSum / (sibHi - sibLo) : 0;
  const pF1Low = bandPowerScratch[0];
  const pF1High = bandPowerScratch[1];
  const pF2Back = bandPowerScratch[2];
  const pF2Front = bandPowerScratch[3];

  const vocalTotal = pF1Low + pF1High + pF2Back + pF2Front + 1e-10;
  const total = vocalTotal + pSib;
  const totalDb = 10 * Math.log10(total + 1e-30);
  if (totalDb < SILENT_LEVEL_DB || vocalBins === 0) {
    return writeSilentCues(out);
  }
  // Loudness confidence: only emit useful acoustic tendencies above the ambient floor
  const level = clamp((totalDb + 64) / 26, 0, 1);

  const l1Low = 10 * Math.log10(pF1Low + 1e-30);
  const l1High = 10 * Math.log10(pF1High + 1e-30);
  const l2Back = 10 * Math.log10(pF2Back + 1e-30);
  const l2Front = 10 * Math.log10(pF2Front + 1e-30);
  const f1Db = Math.max(l1Low, l1High);
  const spreadDb = l2Front - 0.5 * (l1High + l2Back);
  const roundDb = f1Db - l2Back;

  const flatnessDb = dbSum / vocalBins - 10 * Math.log10(vocalPowerSum / vocalBins + 1e-30);
  const f2Presence = clamp(
    (Math.max(l2Back, l2Front) - f1Db - F2_PRESENCE_FLOOR_DB) / F2_PRESENCE_RAMP_DB,
    0,
    1
  );
  const voicing =
    clamp((FLATNESS_NOISE_DB - flatnessDb) / (FLATNESS_NOISE_DB - FLATNESS_VOICED_DB), 0, 1) *
    f2Presence;
  const sibShare = pSib / total;

  if (
    voicing >= 0.9 &&
    sibShare < 0.2 &&
    dtMicros > 0 &&
    Number.isFinite(spreadDb) &&
    Number.isFinite(roundDb)
  ) {
    if (!Number.isFinite(tracker.spreadMeanDb)) tracker.spreadMeanDb = SPREAD_PRIOR_DB;
    if (!Number.isFinite(tracker.roundMeanDb)) tracker.roundMeanDb = ROUND_PRIOR_DB;
    if (!Number.isFinite(tracker.voicedSec)) tracker.voicedSec = 0;
    const dtSec = dtMicros * 1e-6;
    const tau = Math.min(FORMANT_MEAN_TAU_SEC, FORMANT_PRIOR_SEC + tracker.voicedSec);
    const a = 1 - Math.exp(-dtSec / tau);
    if (spreadDb < tracker.spreadMeanDb) {
      tracker.roundMeanDb += (roundDb - tracker.roundMeanDb) * a;
    }
    tracker.spreadMeanDb += (spreadDb - tracker.spreadMeanDb) * a;
    tracker.voicedSec = Math.min(FORMANT_MEAN_TAU_SEC, tracker.voicedSec + dtSec);
  }

  // I/E: front F2 above the voice's average. O/U: front F2 below it while F1 dominates the
  // 1000-1700 Hz region as much as in the voice's other non-front vowels; A puts its F2 there, so
  // it reads as neither.
  const spread = (spreadDb - tracker.spreadMeanDb) / SPREAD_SCALE_DB;
  const round =
    clamp(-spread, 0, 1) * clamp(1 + (roundDb - tracker.roundMeanDb) / ROUND_SCALE_DB, 0, 1);
  out.sibilance = clamp(sibShare * 2.4, 0, 1) * voicing;
  out.formBias = (clamp(spread, 0, 1) - round) * voicing;
  out.roundBias = round * voicing;
  out.confidence = level * voicing;
  return out;
}

/** Convenience wrapper returning a freshly allocated LiveFormantCues snapshot. */
export function extractLiveFormantCues(
  freqDb: Float32Array,
  sampleRate: number,
  tracker?: LiveFormantTracker
): LiveFormantCues {
  return extractLiveFormantCuesInto(
    createLiveFormantCues(),
    freqDb,
    sampleRate,
    tracker ?? createLiveFormantTracker(),
    16_667
  );
}

function isAudioContextRunning(ctx: AudioContext): boolean {
  return ctx.state === 'running';
}

function safeResumeAudioContext(ctx: AudioContext): Promise<void> {
  if (ctx.state === 'closed' || ctx.state === 'running') return Promise.resolve();
  try {
    return Promise.resolve(ctx.resume()).catch(() => undefined);
  } catch {
    return Promise.resolve();
  }
}

function safeCloseAudioContext(ctx: AudioContext): void {
  if (ctx.state === 'closed') return;
  try {
    void Promise.resolve(ctx.close()).catch(() => undefined);
  } catch {
    // ignore close errors on already-torn-down contexts
  }
}

export const AUDIO_LIPSYNC_RESUME_TIMEOUT_MS = 1_500;
export const AUDIO_LIPSYNC_RESUME_RETRY_COOLDOWN_MS = 1_000;

export interface AudioLipSyncAnalyzerOptions {
  audioContextCtor?: typeof AudioContext;
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
  audioResumeTimeoutMs?: number;
  resumeRetryCooldownMs?: number;
}

export interface AudioLipSyncSampleOptions {
  /** Frame delta in seconds so lip envelope stays identical across 60Hz/120Hz/144Hz displays. */
  dtSec?: number;
  /** Tracking smoothing slider [0.05..0.85] (default 0.35). Higher = softer/slower lip motion. */
  smoothing?: number;
  /** Expression/mouth sensitivity multiplier [0.5..2.0] (default 1.0). */
  sensitivity?: number;
  /** Independent microphone lip transition speed [0.3..1.5] (default 1.0 when omitted; lower = slower/smoother). */
  lipSpeed?: number;
}

export interface AudioLipSyncFrame {
  /** Smoothed mouth openness [0..1] (`ParamMouthOpenY`). */
  open: number;
  /** Gentle vowel spread/narrow cue [-1..1] from F1/F2 formants (`ParamMouthForm`). */
  form: number;
  /** Gentle lip rounding cue [0..1] for O/U vowels (`ParamMouthFunnel`). */
  funnel: number;
  /** Subtle lip pucker cue [0..1] for U vowels (`ParamMouthPucker`). */
  pucker: number;
  /** Normalized voice activity [0..1] for blending vowel cues without disturbing resting expressions. */
  activity: number;
}

export function createAudioLipSyncFrame(): AudioLipSyncFrame {
  return { open: 0, form: 0, funnel: 0, pucker: 0, activity: 0 };
}

function writeAudioLipSyncFrame(
  out: AudioLipSyncFrame,
  open: number,
  form: number,
  funnel: number,
  pucker: number,
  activity: number
): AudioLipSyncFrame {
  out.open = open;
  out.form = form;
  out.funnel = funnel;
  out.pucker = pucker;
  out.activity = activity;
  return out;
}

/**
 * Blends a microphone lip-sync frame onto `working` mouth params: open takes the max, vowel form
 * merges in proportion to voice activity, and funnel/pucker take the max.
 */
export function applyAudioLipSyncToParams(working: ParamValues, lip: AudioLipSyncFrame): void {
  if (lip.open > 0.001) {
    working.ParamMouthOpenY = Math.max(working.ParamMouthOpenY, lip.open);
  }
  if (lip.activity > 0.01) {
    const blend = lip.activity * 0.82;
    working.ParamMouthForm = Math.max(
      -1,
      Math.min(1, working.ParamMouthForm + (lip.form - working.ParamMouthForm * 0.32) * blend)
    );
    working.ParamMouthFunnel = Math.max(working.ParamMouthFunnel, lip.funnel);
    working.ParamMouthPucker = Math.max(working.ParamMouthPucker, lip.pucker);
  }
}

// Matches the former AnalyserNode smoothingTimeConstant 0.65 at 60 Hz.
const MIC_SPECTRUM_TAU_SEC = analyserSmoothingTauSec(0.65);
const NOISE_FLOOR_START = 0.018;
// The noise floor may only rise to the quietest level heard over the last one to two windows.
// Speech dips between syllables and breaths, so it never counts as noise; a steady hum does.
const NOISE_MIN_WINDOW_SEC = 3;

export class AudioLipSyncAnalyzer {
  private ctx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private stream: MediaStream | null = null;
  private data: Uint8Array<ArrayBuffer> | null = null;
  private freqDb: Float32Array<ArrayBuffer> | null = null;
  private freqMag: Float32Array<ArrayBuffer> | null = null;
  private readonly formantScratch = createLiveFormantCues();
  private formantTracker = createLiveFormantTracker();
  private readonly frameScratch = createAudioLipSyncFrame();
  private envVol = 0;
  private smoothVol = 0;
  private smoothForm = 0;
  private smoothFunnel = 0;
  private smoothPucker = 0;
  private holdTimer = 0;
  private noiseFloor = NOISE_FLOOR_START;
  private noiseWindowSec = 0;
  private noiseWindowMin = Infinity;
  private prevNoiseWindowMin = 0;
  private sessionSeq = 0;
  private resumeToken = 0;
  private resumeInFlight = false;
  private lastResumeAttemptMs = -Infinity;
  private cancelResumeWait: (() => void) | null = null;
  private removeGestureUnlock: (() => void) | null = null;
  private readonly audioContextCtor?: typeof AudioContext;
  private readonly getUserMediaImpl?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
  private readonly audioResumeTimeoutMs: number;
  private readonly resumeRetryCooldownMs: number;

  constructor(options?: AudioLipSyncAnalyzerOptions) {
    this.audioContextCtor = options?.audioContextCtor;
    this.getUserMediaImpl = options?.getUserMedia;
    this.audioResumeTimeoutMs =
      options?.audioResumeTimeoutMs !== undefined &&
      Number.isFinite(options.audioResumeTimeoutMs) &&
      options.audioResumeTimeoutMs >= 0
        ? options.audioResumeTimeoutMs
        : AUDIO_LIPSYNC_RESUME_TIMEOUT_MS;
    this.resumeRetryCooldownMs =
      options?.resumeRetryCooldownMs !== undefined &&
      Number.isFinite(options.resumeRetryCooldownMs) &&
      options.resumeRetryCooldownMs >= 0
        ? options.resumeRetryCooldownMs
        : AUDIO_LIPSYNC_RESUME_RETRY_COOLDOWN_MS;
  }

  private resolveAudioContextCtor(): typeof AudioContext | null {
    if (this.audioContextCtor) return this.audioContextCtor;
    const host = (typeof window !== 'undefined' ? window : globalThis) as unknown as {
      AudioContext?: typeof AudioContext;
      webkitAudioContext?: typeof AudioContext;
    };
    return host.AudioContext ?? host.webkitAudioContext ?? null;
  }

  private triggerContextResume(ctx: AudioContext): Promise<void> {
    const token = ++this.resumeToken;
    this.resumeInFlight = true;
    this.lastResumeAttemptMs = performance.now();
    return safeResumeAudioContext(ctx).finally(() => {
      if (this.ctx === ctx && this.resumeToken === token) {
        this.resumeInFlight = false;
      }
      if (this.ctx === ctx && isAudioContextRunning(ctx)) {
        this.detachGestureUnlock();
      }
    });
  }

  private detachGestureUnlock(): void {
    if (this.removeGestureUnlock) {
      this.removeGestureUnlock();
      this.removeGestureUnlock = null;
    }
  }

  private attachGestureUnlock(ctx: AudioContext, seq: number): void {
    if (this.removeGestureUnlock || seq !== this.sessionSeq || this.ctx !== ctx) return;
    if (ctx.state === 'closed' || isAudioContextRunning(ctx)) return;
    const host = typeof window !== 'undefined' ? window : null;
    if (
      !host ||
      typeof host.addEventListener !== 'function' ||
      typeof host.removeEventListener !== 'function'
    ) {
      return;
    }
    const events: Array<keyof WindowEventMap> = ['pointerdown', 'touchend', 'keydown'];
    const onGesture = (event?: Event) => {
      if (event?.type === 'keydown' && (event as KeyboardEvent).repeat) return;
      if (
        seq !== this.sessionSeq ||
        this.ctx !== ctx ||
        ctx.state === 'closed' ||
        isAudioContextRunning(ctx)
      ) {
        this.detachGestureUnlock();
        return;
      }
      void this.triggerContextResume(ctx);
    };
    for (const event of events) {
      host.addEventListener(event, onGesture, { capture: true, passive: true });
    }
    this.removeGestureUnlock = () => {
      for (const event of events) {
        host.removeEventListener(event, onGesture, { capture: true });
      }
    };
  }

  private waitForResume(promise: Promise<void>, seq: number): Promise<void> {
    if (seq !== this.sessionSeq) return Promise.resolve();
    return new Promise<void>((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        globalThis.clearTimeout(timer);
        if (this.cancelResumeWait === finish) {
          this.cancelResumeWait = null;
        }
        resolve();
      };
      const timer = globalThis.setTimeout(finish, this.audioResumeTimeoutMs);
      this.cancelResumeWait = finish;
      void promise.finally(finish);
    });
  }

  public async start(onEnded?: () => void): Promise<void> {
    this.stop();
    const seq = ++this.sessionSeq;

    const requestUserMedia =
      this.getUserMediaImpl ??
      (typeof navigator !== 'undefined' && navigator.mediaDevices?.getUserMedia
        ? (constraints: MediaStreamConstraints) => navigator.mediaDevices.getUserMedia(constraints)
        : null);
    if (!requestUserMedia) {
      throw new Error('Microphone access is unavailable.');
    }

    const Ctor = this.resolveAudioContextCtor();
    if (!Ctor) {
      throw new Error('AudioContext is unavailable.');
    }

    // Create and pre-unlock the AudioContext synchronously inside the user-gesture
    // stack before awaiting getUserMedia() so Safari/iOS does not leave it suspended.
    const ctx = new Ctor();
    this.ctx = ctx;

    let initialResumeSettled = false;
    let initialResumePromise: Promise<void> | null = null;
    if (ctx.state !== 'running') {
      initialResumePromise = this.triggerContextResume(ctx).finally(() => {
        initialResumeSettled = true;
      });
    }

    try {
      const stream = await requestUserMedia({ audio: true, video: false });
      if (seq !== this.sessionSeq) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      this.stream = stream;
      const audioTracks = stream.getAudioTracks();
      for (const track of audioTracks) {
        track.addEventListener(
          'ended',
          () => {
            if (seq !== this.sessionSeq) return;
            this.stop();
            onEnded?.();
          },
          { once: true }
        );
      }
      if (audioTracks.some((track) => track.readyState === 'ended')) {
        this.stop();
        onEnded?.();
        return;
      }
      const src = ctx.createMediaStreamSource(this.stream);
      this.sourceNode = src;
      this.analyser = ctx.createAnalyser();
      // 1024 samples (~21.3ms at 48kHz) spans 2+ full fundamental voice cycles, eliminating
      // sub-cycle RMS beat aliasing that caused rapid mouth jitter on low-pitched voices.
      this.analyser.fftSize = 1024;
      // Spectrum smoothing runs in getMouthStateInto with the frame dt, so it is frame-rate independent.
      if ('smoothingTimeConstant' in this.analyser) {
        this.analyser.smoothingTimeConstant = 0;
      }
      src.connect(this.analyser);
      const sampleCount = this.analyser.fftSize || this.analyser.frequencyBinCount || 1024;
      this.data = new Uint8Array(new ArrayBuffer(sampleCount));
      const binCount = this.analyser.frequencyBinCount || Math.floor(sampleCount / 2);
      this.freqDb =
        typeof this.analyser.getFloatFrequencyData === 'function' && binCount > 0
          ? new Float32Array(new ArrayBuffer(binCount * 4))
          : null;
      this.freqMag = this.freqDb
        ? new Float32Array(
            new ArrayBuffer(
              spectrumBinsThroughHz(LIVE_FORMANT_MAX_HZ, binCount, ctx.sampleRate || 48000) * 4
            )
          )
        : null;

      if (ctx.state !== 'closed' && !isAudioContextRunning(ctx)) {
        // Retry once after getUserMedia() granted microphone capture (even if the
        // pre-permission resume parked outside a user gesture, e.g. Desktop Pet IPC),
        // waiting within one bounded timeout window.
        const postGumResume = this.triggerContextResume(ctx);
        const resumeReady =
          initialResumePromise && !initialResumeSettled
            ? new Promise<void>((resolve) => {
                void initialResumePromise.finally(() => {
                  if (isAudioContextRunning(ctx)) resolve();
                });
                void postGumResume.finally(resolve);
              })
            : postGumResume;
        await this.waitForResume(resumeReady, seq);
        if (seq !== this.sessionSeq) return;
        if (!isAudioContextRunning(ctx)) {
          this.attachGestureUnlock(ctx, seq);
        }
      }
    } catch (err) {
      if (seq === this.sessionSeq) {
        this.stop();
      }
      throw err;
    }
  }

  public isRunning(): boolean {
    return this.stream !== null && this.analyser !== null;
  }

  public stop(): void {
    this.sessionSeq++;
    this.resumeToken++;
    this.detachGestureUnlock();
    if (this.cancelResumeWait) {
      this.cancelResumeWait();
      this.cancelResumeWait = null;
    }
    this.resumeInFlight = false;
    this.lastResumeAttemptMs = -Infinity;
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore disconnect errors on already-torn-down nodes
      }
      this.sourceNode = null;
    }
    if (this.analyser) {
      try {
        this.analyser.disconnect();
      } catch {
        // Ignore disconnect errors on already-torn-down nodes
      }
      this.analyser = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.ctx) {
      const ctx = this.ctx;
      this.ctx = null;
      safeCloseAudioContext(ctx);
    }
    this.data = null;
    this.freqDb = null;
    this.freqMag = null;
    this.formantTracker = createLiveFormantTracker();
    this.envVol = 0;
    this.smoothVol = 0;
    this.smoothForm = 0;
    this.smoothFunnel = 0;
    this.smoothPucker = 0;
    this.holdTimer = 0;
    this.noiseFloor = NOISE_FLOOR_START;
    this.noiseWindowSec = 0;
    this.noiseWindowMin = Infinity;
    this.prevNoiseWindowMin = 0;
  }

  public getMouthOpen(options?: AudioLipSyncSampleOptions): number {
    return this.getMouthStateInto(this.frameScratch, options).open;
  }

  /** Samples the current mouth state into `out` and returns it; allocates nothing per call. */
  public getMouthStateInto(
    out: AudioLipSyncFrame,
    options?: AudioLipSyncSampleOptions
  ): AudioLipSyncFrame {
    if (!this.analyser || !this.data) {
      return writeAudioLipSyncFrame(out, 0, 0, 0, 0, 0);
    }
    if (!Number.isFinite(this.envVol)) this.envVol = 0;
    if (!Number.isFinite(this.smoothVol)) this.smoothVol = 0;
    if (!Number.isFinite(this.smoothForm)) this.smoothForm = 0;
    if (!Number.isFinite(this.smoothFunnel)) this.smoothFunnel = 0;
    if (!Number.isFinite(this.smoothPucker)) this.smoothPucker = 0;
    if (!Number.isFinite(this.holdTimer)) this.holdTimer = 0;
    if (!Number.isFinite(this.noiseFloor)) this.noiseFloor = NOISE_FLOOR_START;
    // Explicit `options != null` instead of `options?.x`: merging `undefined` with a double
    // option boxes a HeapNumber on every frame.
    const dt =
      options != null &&
      options.dtSec !== undefined &&
      Number.isFinite(options.dtSec) &&
      options.dtSec > 0
        ? clamp(options.dtSec, 1 / 300, 0.1)
        : 1 / 30;
    if (this.ctx && this.ctx.state !== 'running') {
      if (this.ctx.state !== 'closed') {
        this.attachGestureUnlock(this.ctx, this.sessionSeq);
        const now = performance.now();
        if (!this.resumeInFlight && now - this.lastResumeAttemptMs >= this.resumeRetryCooldownMs) {
          void this.triggerContextResume(this.ctx);
        }
      } else {
        this.detachGestureUnlock();
      }
      const decay = Math.exp(-dt / 0.06);
      this.envVol *= decay;
      this.smoothVol *= decay;
      this.smoothForm *= decay;
      this.smoothFunnel *= decay;
      this.smoothPucker *= decay;
      this.holdTimer = 0;
      if (this.smoothVol < 1e-3) {
        this.envVol = 0;
        this.smoothVol = 0;
        this.smoothForm = 0;
        this.smoothFunnel = 0;
        this.smoothPucker = 0;
        return writeAudioLipSyncFrame(out, 0, 0, 0, 0, 0);
      }
      const act = clamp((this.smoothVol - 0.06) / 0.24, 0, 1);
      return writeAudioLipSyncFrame(
        out,
        this.smoothVol,
        this.smoothForm * act,
        this.smoothFunnel * act,
        this.smoothPucker * act,
        act
      );
    }
    if (this.ctx && isAudioContextRunning(this.ctx)) {
      this.resumeInFlight = false;
    }
    if (this.removeGestureUnlock) {
      this.detachGestureUnlock();
    }
    this.analyser.getByteTimeDomainData(this.data);
    const len = this.data.length;
    if (len === 0) {
      return writeAudioLipSyncFrame(out, this.smoothVol, 0, 0, 0, 0);
    }

    // Remove per-window DC offset so inexpensive USB mics with static bias never trigger idle opening
    let mean = 0;
    for (let i = 0; i < len; i++) {
      mean += (this.data[i] - 128) / 128;
    }
    mean /= len;

    let sumSq = 0;
    for (let i = 0; i < len; i++) {
      const centered = (this.data[i] - 128) / 128 - mean;
      sumSq += centered * centered;
    }
    const rms = Math.sqrt(sumSq / len);

    // Slow adaptive noise floor: tracks down quickly, rises gently toward the recent minimum level
    this.noiseWindowMin = Math.min(this.noiseWindowMin, rms);
    const recentMin = Math.min(this.noiseWindowMin, this.prevNoiseWindowMin);
    if (rms < this.noiseFloor) {
      this.noiseFloor += (rms - this.noiseFloor) * (1 - Math.exp(-dt / 0.25));
    } else if (recentMin > this.noiseFloor && recentMin < this.noiseFloor + 0.025) {
      this.noiseFloor = Math.min(
        0.06,
        this.noiseFloor + (recentMin - this.noiseFloor) * (1 - Math.exp(-dt / 2.5))
      );
    }
    this.noiseWindowSec += dt;
    if (this.noiseWindowSec >= NOISE_MIN_WINDOW_SEC) {
      this.prevNoiseWindowMin = this.noiseWindowMin;
      this.noiseWindowMin = Infinity;
      this.noiseWindowSec = 0;
    }

    // Reuse repository FFT formant cues (F1/F2 spread/roundness + voiceless sibilant damping)
    let sibDamp = 1;
    let targetForm = 0;
    let targetFunnel = 0;
    let targetPucker = 0;
    if (this.freqDb && this.freqMag && typeof this.analyser.getFloatFrequencyData === 'function') {
      const dtMicros = Math.round(dt * 1e6);
      this.analyser.getFloatFrequencyData(this.freqDb);
      smoothSpectrumDbInPlace(this.freqDb, this.freqMag, dtMicros, MIC_SPECTRUM_TAU_SEC);
      const sampleRate =
        this.ctx && Number.isFinite(this.ctx.sampleRate) && this.ctx.sampleRate > 0
          ? this.ctx.sampleRate
          : 48000;
      const formant = extractLiveFormantCuesInto(
        this.formantScratch,
        this.freqDb,
        sampleRate,
        this.formantTracker,
        dtMicros
      );
      if (formant.confidence > 0.12) {
        const conf = formant.confidence;
        sibDamp = 1 - formant.sibilance * conf * 0.36;
        targetForm = clamp(formant.formBias * 0.62 * conf, -0.55, 0.65);
        targetFunnel = clamp(formant.roundBias * 0.72 * conf, 0, 0.75);
        targetPucker = clamp(formant.roundBias * 0.34 * conf, 0, 0.38);
      }
    }

    const smoothing = clamp(
      options != null && options.smoothing != null && Number.isFinite(options.smoothing)
        ? options.smoothing
        : 0.35,
      0.05,
      0.85
    );
    const sensitivity = clamp(
      options != null && options.sensitivity != null && Number.isFinite(options.sensitivity)
        ? options.sensitivity
        : 1.0,
      0.35,
      2.0
    );
    const lipSpeed = clamp(
      options != null && options.lipSpeed != null && Number.isFinite(options.lipSpeed)
        ? options.lipSpeed
        : 1.0,
      0.25,
      1.6
    );
    const gateLow = Math.max(0.022, this.noiseFloor * 1.45 + 0.008);
    const gateSpan = 0.18 / sensitivity;

    // Soft-knee noise gate + natural voice compression (avoids binary 0/1 clipping while keeping quiet vowels audible)
    const x = clamp((rms - gateLow) / gateSpan, 0, 1);
    const u = Math.min(1, x / 0.2);
    const knee = u * u * (3 - 2 * u);
    const target = x > 0 ? clamp(Math.pow(x, 0.72) * (0.25 + 0.75 * knee) * sibDamp, 0, 1) : 0;

    // Two-stage dt-invariant vocal muscle envelope + slew-rate limiter:
    // Stage 1: smooth attack, syllable peak hold (bridges 40-70ms plosive dips), and natural release
    // Stage 2: jaw/lip inertial follow capped by dt-invariant max open/close velocity across 60/144/240Hz
    const smBase = 0.55 + (smoothing / 0.35) * 0.45;
    const smScale = smBase * (1 + Math.max(0, smoothing - 0.35) * 0.85);
    const invSpeed = 1 / lipSpeed;
    const speedPow85 = Math.pow(invSpeed, 0.85);
    const tauAttack = 0.036 * smScale * speedPow85;
    const tauRelease = 0.105 * smScale * Math.pow(invSpeed, 0.9);
    const tauMuscle = 0.032 * smScale * speedPow85;
    const tauShape = 0.105 * smScale * speedPow85;
    const holdDur = 0.036 * smScale * Math.pow(invSpeed, 0.7);
    const maxOpenDelta = ((10.5 * lipSpeed) / smScale) * dt;
    const maxCloseDelta = ((5.2 * lipSpeed) / smScale) * dt;

    if (target >= this.envVol) {
      this.envVol += (target - this.envVol) * (1 - Math.exp(-dt / tauAttack));
      if (this.envVol > 0.08) {
        this.holdTimer = holdDur;
      }
    } else if (this.holdTimer > 0) {
      this.holdTimer = Math.max(0, this.holdTimer - dt);
      this.envVol += (target - this.envVol) * (1 - Math.exp(-dt / (tauRelease * 2.2)));
    } else {
      this.envVol += (target - this.envVol) * (1 - Math.exp(-dt / tauRelease));
    }

    const nextSmooth =
      this.smoothVol + (this.envVol - this.smoothVol) * (1 - Math.exp(-dt / tauMuscle));
    const deltaSmooth = nextSmooth - this.smoothVol;
    if (deltaSmooth > maxOpenDelta) {
      this.smoothVol += maxOpenDelta;
    } else if (deltaSmooth < -maxCloseDelta) {
      this.smoothVol -= maxCloseDelta;
    } else {
      this.smoothVol = nextSmooth;
    }
    const aShape = 1 - Math.exp(-dt / tauShape);
    this.smoothForm += (targetForm - this.smoothForm) * aShape;
    this.smoothFunnel += (targetFunnel - this.smoothFunnel) * aShape;
    this.smoothPucker += (targetPucker - this.smoothPucker) * aShape;

    if (this.smoothVol < 0.002 && target === 0) {
      this.smoothVol = 0;
    }

    const actT = clamp((this.smoothVol - 0.06) / 0.24, 0, 1);
    const activity = actT * actT * (3 - 2 * actT);
    return writeAudioLipSyncFrame(
      out,
      this.smoothVol,
      this.smoothForm * activity,
      this.smoothFunnel * activity,
      this.smoothPucker * activity,
      activity
    );
  }
}
