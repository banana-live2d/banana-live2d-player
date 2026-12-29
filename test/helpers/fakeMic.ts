/** A microphone that plays a waveform the test describes, and the Web Audio graph behind it. */
import { vi } from 'vitest';
import type { AudioLipSyncAnalyzer, AudioLipSyncSampleOptions } from '../../src/lipsync.ts';
import { ListeningTarget } from './fakePage.ts';

const SAMPLE_RATE = 48000;

/** Signal value (-1..1) at a time in seconds. */
export type Waveform = (seconds: number) => number;

/** Steady tone of the given loudness (root mean square). */
export const tone =
  (rms: number, hz = 330): Waveform =>
  (t) =>
    rms * Math.SQRT2 * Math.sin(2 * Math.PI * hz * t);

export const silence: Waveform = () => 0;

export interface FakeMicOptions {
  trackState?: 'live' | 'ended';
  /** Fills the spectrum in decibels; without it the analyser node has no spectrum. */
  spectrum?: (this: { smoothingTimeConstant: number }, bins: Float32Array) => void;
}

export function createMic(options: FakeMicOptions = {}) {
  const track = Object.assign(new ListeningTarget(), {
    readyState: options.trackState ?? 'live',
    stop: vi.fn(),
  });
  const mic = {
    track,
    /** Seconds since recording began. */
    time: 0,
    hears: silence,
    contextState: 'running' as AudioContextState,
    /** Constructor options for the analyzer under test. */
    wiring: {
      audioContextCtor: class {
        readonly sampleRate = SAMPLE_RATE;
        get state() {
          return mic.contextState;
        }
        async resume() {}
        async close() {
          mic.contextState = 'closed';
        }
        createMediaStreamSource() {
          return { connect() {}, disconnect() {} };
        }
        createAnalyser() {
          return {
            fftSize: 2048,
            frequencyBinCount: 512,
            smoothingTimeConstant: 0.8,
            disconnect() {},
            getByteTimeDomainData(samples: Uint8Array) {
              for (let i = 0; i < samples.length; i++) {
                const value = mic.hears(mic.time + i / SAMPLE_RATE);
                samples[i] = Math.min(255, Math.max(0, Math.round(128 * (1 + value))));
              }
            },
            ...(options.spectrum && { getFloatFrequencyData: options.spectrum }),
          };
        }
      } as unknown as typeof AudioContext,
      getUserMedia: async () =>
        ({ getTracks: () => [track], getAudioTracks: () => [track] }) as unknown as MediaStream,
    },
    /** Plays a sound for a while and returns how far the mouth was open on every drawn frame. */
    play(
      analyzer: AudioLipSyncAnalyzer,
      sound: Waveform,
      seconds: number,
      { fps = 60, ...sampling }: AudioLipSyncSampleOptions & { fps?: number } = {}
    ): number[] {
      mic.hears = sound;
      return Array.from({ length: Math.round(seconds * fps) }, () => {
        mic.time += 1 / fps;
        return analyzer.getMouthOpen({ dtSec: 1 / fps, ...sampling });
      });
    },
  };
  return mic;
}
