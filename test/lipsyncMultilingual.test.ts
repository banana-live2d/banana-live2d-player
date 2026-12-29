import { describe, expect, it } from 'vitest';
import {
  analyzeAudioBuffer,
  buildVisemeTimeline,
  findSegmentByChar,
  hasAudibleEnergy,
  sampleAudioFrame,
} from '../src/lipsync.ts';

/** The mouth shapes of a text, one letter each, with `-` for a closed mouth. */
async function mouthShapes(text: string): Promise<string> {
  const { segments } = await buildVisemeTimeline(text, 1);
  return segments.map(({ viseme }) => (viseme === 'REST' ? '-' : viseme)).join('');
}

const vowels = async (text: string) => (await mouthShapes(text)).replaceAll('-', '');

describe('Japanese mouth shapes', () => {
  it.each([
    ['A', 'やヤわヷ'],
    ['I', 'ゐヸ'],
    ['U', 'ゆユゔヴ'],
    ['E', 'ゑヹ'],
    ['O', 'よヨをヺ'],
  ])('reads the vowel %s in each of %s', async (vowel, letters) => {
    for (const kana of letters) {
      expect(await vowels(kana), kana).toBe(vowel);
      expect((await buildVisemeTimeline(kana, 1)).totalMs).toBeGreaterThan(0);
    }
  });
});

describe('Korean mouth shapes', () => {
  const GREETING = '안녕하세요';

  it('splits a syllable block into its glide and vowel', async () => {
    // an - n(i)eo - ha - se - (i)o
    expect(await vowels(GREETING)).toBe('AIOAEIO');
    expect((await buildVisemeTimeline(GREETING, 1)).totalMs).toBeGreaterThan(700);
  });

  it('reads text whose blocks are stored as separate letters the same way', async () => {
    const apart = GREETING.normalize('NFD');
    expect(apart.length).toBeGreaterThan(GREETING.length);
    expect(await mouthShapes(apart)).toBe(await mouthShapes(GREETING));
    // Characters 0-2 are the first block; the second one begins with the glide.
    const timeline = await buildVisemeTimeline(apart, 1);
    expect(findSegmentByChar(timeline, 3)?.viseme).toBe('I');
  });

  it('closes the lips before a vowel that begins with m, b, bb or p', async () => {
    for (const block of '마바빠파') expect(await mouthShapes(block), block).toMatch(/^-A/);
  });

  it('gives chat letters without a block a shape too', async () => {
    expect(await vowels('ㅠㅠ')).toBe('IUIU');
    expect(await vowels('ㅋㅋㅋ')).not.toBe('');
  });
});

describe('speech in a recording', () => {
  /** Analyses a 250 Hz tone whose loudness changes as listed: [milliseconds, loudness]. */
  function analyse(...parts: Array<[ms: number, rms: number]>) {
    const samples = parts.flatMap(([ms, rms]) =>
      Array.from({ length: ms * 16 }, (_, i) => rms * Math.SQRT2 * Math.sin((Math.PI * i) / 32))
    );
    return analyzeAudioBuffer({
      sampleRate: 16000,
      length: samples.length,
      duration: samples.length / 16000,
      numberOfChannels: 1,
      getChannelData: () => Float32Array.from(samples),
    } as unknown as AudioBuffer);
  }

  it('is found when the recording has no silence to compare with', () => {
    const loud = analyse([400, 0.2]);
    expect(loud.islands).toHaveLength(1);
    expect(sampleAudioFrame(loud, 200).energy).toBeGreaterThan(0.9);
    expect(hasAudibleEnergy(loud)).toBe(true);
  });

  it('includes a quiet stretch before a loud one', () => {
    const rising = analyse([400, 0.045], [120, 0.35]);
    expect(rising.islands).toHaveLength(1);
    expect(sampleAudioFrame(rising, 210)).toMatchObject({ voiced: true });
    expect(sampleAudioFrame(rising, 210).energy).toBeGreaterThan(0.15);
  });

  it('is not found in faint noise', () => {
    const faint = analyse([600, 0.0012]);
    expect(faint.islands).toEqual([]);
    expect(hasAudibleEnergy(faint)).toBe(false);
  });
});
