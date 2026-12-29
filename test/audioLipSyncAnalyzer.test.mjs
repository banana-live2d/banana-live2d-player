import { describe, expect, it } from 'vitest';
import { AudioLipSyncAnalyzer } from '../src/engine/audioLipSync.ts';
import { createDefaultTrackingConfig, mergeTrackingConfig } from '../src/types/live2d.ts';
import { createMic, silence, tone } from './helpers/fakeMic.ts';

/** Starts an analyzer on a fake microphone. `play` feeds it a sound and returns the mouth openings. */
async function openMic(settings = {}) {
  const mic = createMic();
  const analyzer = new AudioLipSyncAnalyzer(mic.wiring);
  await analyzer.start();
  return {
    play: (sound, seconds) => mic.play(analyzer, sound, seconds, settings),
    time: () => mic.time,
  };
}

/** Loudness over time from [seconds, loudness] parts; a voiced part swells and fades like a syllable. */
function speech(parts) {
  let end = 0;
  const timed = parts.map(([seconds, rms]) => {
    const start = end;
    end += seconds;
    return { start, end, rms };
  });
  return {
    seconds: end,
    loudness(t) {
      const part = timed.find((p) => t < p.end);
      if (!part || part.rms < 0.05) return part?.rms ?? 0;
      return part.rms * Math.sin((Math.PI * (t - part.start)) / (part.end - part.start));
    },
  };
}

/** Total distance the mouth travels, and its fastest movement per second. */
function motion(openings, fps) {
  const steps = openings.slice(1).map((value, i) => Math.abs(value - openings[i]));
  return { travel: steps.reduce((sum, step) => sum + step, 0), speed: Math.max(...steps) * fps };
}

describe('microphone mouth opening', () => {
  it('ignores the constant offset of a cheap microphone but hears a voice on top of it', async () => {
    const mic = await openMic();
    const offset = 0.26;
    expect(new Set(mic.play(() => offset, 0.5))).toEqual(new Set([0]));
    const voice = tone(0.22, 180);
    expect(Math.max(...mic.play((t) => offset + voice(t), 0.25))).toBeGreaterThan(0.55);
  });

  it('opens, holds and closes in the same time on 60 and 144 Hz displays', async () => {
    const run = async (fps) => {
      const mic = await openMic({ fps });
      const last = (sound, seconds) => mic.play(sound, seconds).at(-1);
      return {
        vowel: last(tone(0.2), 0.1),
        gap: last(silence, 0.045),
        pause: last(silence, 0.45),
      };
    };
    const [slow, fast] = [await run(60), await run(144)];
    expect(Math.abs(slow.vowel - fast.vowel)).toBeLessThan(0.06);
    for (const { vowel, gap, pause } of [slow, fast]) {
      expect(vowel).toBeGreaterThan(0.45);
      expect(gap).toBeGreaterThan(vowel * 0.95);
      expect(pause).toBeLessThan(0.05);
    }
  });

  it('opens wider with every bit of loudness, without a jump', async () => {
    const levels = Array.from({ length: 60 }, (_, i) => 0.02 + i * 0.003);
    const openings = [];
    for (const rms of levels) {
      const mic = await openMic();
      mic.play(silence, 1.5);
      openings.push(mic.play(tone(rms), 0.8).at(-1));
    }
    const gains = openings.slice(1).map((value, i) => value - openings[i]);
    expect(Math.min(...gains)).toBeGreaterThan(-0.01);
    expect(Math.max(...gains)).toBeLessThan(0.055);
    // A voice barely above the noise only parts the lips.
    const faint = openings[levels.findIndex((rms) => rms > 0.031)];
    expect(faint).toBeGreaterThan(0.01);
    expect(faint).toBeLessThan(0.08);
    expect(openings.at(-1)).toBeGreaterThan(0.9);
  });

  it('keeps hearing a quiet speaker, who pauses, but gets used to a steady hum', async () => {
    const speaker = await openMic();
    const talk = (seconds) => {
      const syllables = Array.from({ length: seconds * 4 }, () => [
        ...speaker.play(tone(0.042), 0.17),
        ...speaker.play(tone(0.007), 0.08),
      ]);
      return Math.max(...syllables.flat());
    };
    talk(2);
    const early = talk(2);
    talk(18);
    expect(early).toBeGreaterThan(0.04);
    expect(talk(2)).toBeGreaterThan(early * 0.9);

    // One vowel held for a while is still a voice.
    const singer = await openMic();
    expect(singer.play(tone(0.042), 2.4).at(-1)).toBeGreaterThan(0.02);

    const fan = await openMic();
    const hum = fan.play(tone(0.037), 15);
    expect(Math.max(...hum.slice(0, 60))).toBeGreaterThan(0);
    expect(hum.at(-1)).toBe(0);
  });
});

describe('lip speed', () => {
  const PLOSIVE = [0.045, 0.008];
  const phrase = speech([
    [0.4, 0.003],
    ...Array.from({ length: 4 }, () => [[0.34, 0.25], PLOSIVE]).flat(),
    [0.1, 0.05],
    [0.5, 0.003],
    ...Array.from({ length: 12 }, () => [[0.11, 0.3], PLOSIVE]).flat(),
    [1, 0.003],
  ]);
  const AFTER_FIRST_SYLLABLE = 0.4 + 0.34 + PLOSIVE[0] / 2;
  const END_OF_BREATH = 0.4 + 4 * (0.34 + PLOSIVE[0]) + 0.1 + 0.48;

  async function speak(lipSpeed, fps = 60) {
    const mic = await openMic({ fps, lipSpeed, sensitivity: 1.15 });
    const voice = tone(1, 155);
    const openings = mic.play((t) => 0.03 + phrase.loudness(t) * voice(t), phrase.seconds);
    return {
      ...motion(openings, fps),
      widest: Math.max(...openings),
      at: (seconds) => openings[Math.round(seconds * fps)],
      end: openings.at(-1),
    };
  }

  it('bridges plosives, closes for a breath, and is shut at the end', async () => {
    const spoken = await speak(0.75);
    expect(spoken.widest).toBeGreaterThan(0.45);
    expect(spoken.at(AFTER_FIRST_SYLLABLE)).toBeGreaterThan(0.5);
    expect(spoken.at(END_OF_BREATH)).toBeLessThan(0.05);
    expect(spoken.end).toBe(0);
  });

  it('calms the mouth when set low', async () => {
    const [lazy, normal, quick] = [await speak(0.35), await speak(0.75), await speak(1)];
    expect(lazy.speed).toBeLessThan(normal.speed * 0.6);
    expect(lazy.speed).toBeLessThan(quick.speed * 0.5);
    expect(lazy.travel).toBeLessThan(quick.travel * 0.6);
    expect(normal.travel).toBeLessThan(quick.travel);
  });

  it('gives the same movement on 60 and 144 Hz displays', async () => {
    const [slow, fast] = [await speak(0.75, 60), await speak(0.75, 144)];
    expect(Math.abs(slow.travel - fast.travel)).toBeLessThan(slow.travel * 0.04);
    expect(Math.abs(slow.speed - fast.speed)).toBeLessThan(slow.speed * 0.04);
  });

  it('is stored as 0.75 unless set, and kept between 0.3 and 1.5', () => {
    const defaults = createDefaultTrackingConfig();
    const stored = (micLipSpeed) => mergeTrackingConfig(defaults, { micLipSpeed }).micLipSpeed;
    expect(defaults.micLipSpeed).toBe(0.75);
    expect([0, 0.3, 0.62, 1.5, 9, NaN].map(stored)).toEqual([0.3, 0.3, 0.62, 1.5, 1.5, 0.75]);
  });
});
