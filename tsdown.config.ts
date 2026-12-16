import { defineConfig } from 'tsdown';
import { StaleGuardRecorder } from 'tsdown-stale-guard';

export default defineConfig({
  entry: {
    index: 'src/index.ts',
    lipsync: 'src/lipsync.ts',
    tracking: 'src/tracking.ts',
  },
  platform: 'browser',
  format: ['esm'],
  fixedExtension: false,
  dts: true,
  clean: true,
  sourcemap: true,
  deps: {
    neverBundle: ['@mediapipe/tasks-vision', 'pinyin-pro'],
  },
  publint: true,
  plugins: [StaleGuardRecorder()],
});
